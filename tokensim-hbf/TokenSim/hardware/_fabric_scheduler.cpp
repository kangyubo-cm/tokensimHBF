#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
struct Obj {
    PyObject *p=nullptr;
    Obj()=default; explicit Obj(PyObject *x):p(x){}
    ~Obj(){Py_XDECREF(p);}
    Obj(const Obj&)=delete; Obj& operator=(const Obj&)=delete;
    Obj(Obj&&o) noexcept:p(o.p){o.p=nullptr;}
    Obj& operator=(Obj&&o) noexcept {if(this!=&o){Py_XDECREF(p);p=o.p;o.p=nullptr;}return *this;}
    operator PyObject*()const{return p;}
    PyObject* release(){PyObject*x=p;p=nullptr;return x;}
};
static void req(bool ok,const char*msg){if(!ok)throw std::runtime_error(msg);}
static Obj attr(PyObject*o,const char*n){return Obj(PyObject_GetAttrString(o,n));}
static double as_double(PyObject*o){double v=PyFloat_AsDouble(o);req(!PyErr_Occurred(),"expected float");return v;}
static long long as_ll(PyObject*o){long long v=PyLong_AsLongLong(o);req(!PyErr_Occurred(),"expected int");return v;}
static unsigned long long as_ull(PyObject*o){auto v=PyLong_AsUnsignedLongLong(o);req(!PyErr_Occurred(),"expected uint");return v;}
static std::string as_text(PyObject*o){const char*s=PyUnicode_AsUTF8(o);req(s,"expected string");return s;}
static void set_double(PyObject*o,const char*n,double v){Obj x(PyFloat_FromDouble(v));req(x.p&&PyObject_SetAttrString(o,n,x.p)==0,"set double");}
static void set_ll(PyObject*o,const char*n,long long v){Obj x(PyLong_FromLongLong(v));req(x.p&&PyObject_SetAttrString(o,n,x.p)==0,"set int");}

struct Resource {
    PyObject *obj=nullptr;
    std::string name;
    double bw=0,lat=0,available=0,busy=0,wait=0,last_ready=0;
    unsigned long long logical=0,physical=0,reservations=0;
};
struct Medium {
    PyObject *obj=nullptr;
    std::string name;
    long long page=0,planes=0,next=0;
    double rbw=0,wbw=0,rlat=0,wlat=0,horizon=0;
    Py_buffer avail{},busy{};
    size_t bus=0;
    bool ssd=false;
    double read_iops=0,write_iops=0,mixed_iops=0;
    unsigned long long io_coalesce=0;
    int last_direction=0; // 0=None, 1=read, 2=write
    double pending_read_until=0,pending_write_until=0;
};
struct Chunk {unsigned long long logical=0,physical=0;};
struct Agg {
    std::string resource,direction;
    unsigned long long logical=0,physical=0;
    double wait=0,busy=0;
};
struct State {
    int stack=0; bool read=true; unsigned long long logical=0;
    double ready=0,completion=0; std::vector<Chunk> chunks; std::vector<Agg> agg;
    unsigned long long physical=0;
};
struct Pending {double ready;int req,chunk;};
struct PendingCmp {
    bool operator()(const Pending&a,const Pending&b)const{
        if(a.ready!=b.ready)return a.ready>b.ready;
        if(a.req!=b.req)return a.req>b.req;
        return a.chunk>b.chunk;
    }
};
struct Event {double ready;long long seq;int req,chunk,stage;};
struct EventCmp {
    bool operator()(const Event&a,const Event&b)const{
        if(a.ready!=b.ready)return a.ready>b.ready;
        return a.seq>b.seq;
    }
};
struct ReservationV {
    std::string name,direction;
    double ready=0,start=0,end=0;
    unsigned long long logical=0,physical=0;
};

static ReservationV reserve_serial(Resource&r,double ready,double duration,
                                   unsigned long long logical,unsigned long long physical,
                                   const std::string&direction){
    req(ready>=0&&duration>=0&&physical>=logical,"invalid serial reservation");
    req(!(ready+1e-15<r.last_ready),"out-of-order serial reservation");
    r.last_ready=ready;
    double start=std::max(ready,r.available);
    double end=start+duration;
    r.available=end;
    r.busy+=duration;
    r.wait+=start-ready;
    r.logical+=logical;r.physical+=physical;r.reservations++;
    return {r.name,direction,ready,start,end,logical,physical};
}
static void add_agg(State&s,const ReservationV&r){
    for(auto &a:s.agg){
        if(a.resource==r.name&&a.direction==r.direction){
            a.logical+=r.logical;a.physical+=r.physical;
            a.wait+=r.start-r.ready;
            a.busy+=r.end-r.start;
            return;
        }
    }
    Agg a;a.resource=r.name;a.direction=r.direction;
    a.logical=r.logical;a.physical=r.physical;
    a.wait=r.start-r.ready;a.busy=r.end-r.start;
    s.agg.push_back(std::move(a));
}
static inline unsigned long long ceil_div_u64(unsigned long long a,unsigned long long b){
    return a?1+(a-1)/b:0;
}
static ReservationV reserve_plane(Medium&m,double ready,unsigned long long logical,
                                  unsigned long long physical,const std::string&direction){
    req(physical>=logical&&physical%(unsigned long long)m.page==0,"bad media physical bytes");
    unsigned long long operations=m.ssd?ceil_div_u64(physical,m.io_coalesce):
                                        physical/(unsigned long long)m.page;
    long long first=m.next;
    m.next=(m.next+(long long)(operations%(unsigned long long)m.planes))%m.planes;
    double earliest=ready,latest=ready;
    if(operations){
        earliest=std::numeric_limits<double>::infinity();
        latest=-std::numeric_limits<double>::infinity();
        double latency=direction=="read"?m.rlat:m.wlat;
        auto *av=(double*)m.avail.buf,*bu=(double*)m.busy.buf;
        unsigned long long active=std::min<unsigned long long>(operations,(unsigned long long)m.planes);
        for(unsigned long long off=0;off<active;off++){
            long long idx=(first+(long long)off)%m.planes;
            unsigned long long count=1+(operations-off-1)/(unsigned long long)m.planes;
            double start=std::max(ready,av[idx]);
            double service=(double)count*latency;
            double end=start+service;
            av[idx]=end;bu[idx]+=service;
            if(start<earliest)earliest=start;
            if(end>latest)latest=end;
        }
        if(latest>m.horizon)m.horizon=latest;
    }
    return {m.name+":planes",direction,ready,earliest,latest,logical,physical};
}
static ReservationV reserve_media_bus(Medium&m,Resource&r,double ready,
                                      unsigned long long logical,unsigned long long physical,
                                      const std::string&direction){
    double bandwidth=direction=="read"?m.rbw:m.wbw;
    double duration=(double)physical/bandwidth;
    if(m.ssd){
        unsigned long long commands=ceil_div_u64(physical,m.io_coalesce);
        double pure=direction=="read"?m.read_iops:m.write_iops;
        double opposite=direction=="read"?m.pending_write_until:m.pending_read_until;
        int dir=direction=="read"?1:2;
        bool mixed=ready<opposite || (m.last_direction!=0 && m.last_direction!=dir && ready<r.available);
        double cap=mixed?std::min(pure,m.mixed_iops):pure;
        duration=std::max(duration,(double)commands/cap);
        ReservationV rv=reserve_serial(r,ready,duration,logical,physical,direction);
        m.last_direction=dir;
        if(dir==1)m.pending_read_until=rv.end;else m.pending_write_until=rv.end;
        return rv;
    }
    return reserve_serial(r,ready,duration,logical,physical,direction);
}
static size_t add_resource(std::vector<Resource>&resources,
                           std::unordered_map<PyObject*,size_t>&index,PyObject*obj){
    auto it=index.find(obj);if(it!=index.end())return it->second;
    Resource r;r.obj=obj;
    Obj name=attr(obj,"name"),bw=attr(obj,"bandwidth_bytes_per_s"),lat=attr(obj,"latency_s"),
        av=attr(obj,"available_s"),busy=attr(obj,"busy_s"),wait=attr(obj,"queue_wait_s"),
        logical=attr(obj,"logical_bytes"),physical=attr(obj,"physical_bytes"),
        reservations=attr(obj,"reservations"),last=attr(obj,"last_ready_s");
    req(name.p&&bw.p&&lat.p&&av.p&&busy.p&&wait.p&&logical.p&&physical.p&&reservations.p&&last.p,"resource attrs");
    r.name=as_text(name);r.bw=as_double(bw);r.lat=as_double(lat);r.available=as_double(av);
    r.busy=as_double(busy);r.wait=as_double(wait);r.logical=as_ull(logical);r.physical=as_ull(physical);
    r.reservations=as_ull(reservations);r.last_ready=as_double(last);
    size_t n=resources.size();resources.push_back(std::move(r));index[obj]=n;return n;
}
static void publish_resource(Resource&r){
    set_double(r.obj,"available_s",r.available);set_double(r.obj,"busy_s",r.busy);
    set_double(r.obj,"queue_wait_s",r.wait);set_double(r.obj,"last_ready_s",r.last_ready);
    set_ll(r.obj,"logical_bytes",(long long)r.logical);set_ll(r.obj,"physical_bytes",(long long)r.physical);
    set_ll(r.obj,"reservations",(long long)r.reservations);
}
static PyObject *schedule(PyObject*,PyObject*args){
    PyObject *fabric,*requests;
    if(!PyArg_ParseTuple(args,"OO",&fabric,&requests))return nullptr;
    std::vector<Medium> media;std::vector<Resource> resources;
    try{
        Obj media_o=attr(fabric,"media"),lr_o=attr(fabric,"link_read"),lw_o=attr(fabric,"link_write"),
            shared_o=attr(fabric,"shared_entry"),chunk_o=attr(fabric,"pipeline_chunk_bytes"),
            slots_o=attr(fabric,"staging_slots_per_stack"),slotbytes_o=attr(fabric,"staging_buffer_bytes_per_slot"),
            linklat_o=attr(fabric,"link_latency_s");
        req(media_o.p&&lr_o.p&&lw_o.p&&shared_o.p&&chunk_o.p&&slots_o.p&&slotbytes_o.p&&linklat_o.p,"fabric attrs");
        Obj mseq(PySequence_Fast(media_o,"media")),lrseq(PySequence_Fast(lr_o,"link_read")),
            lwseq(PySequence_Fast(lw_o,"link_write")),rseq(PySequence_Fast(requests,"requests"));
        req(mseq.p&&lrseq.p&&lwseq.p&&rseq.p,"sequences");
        int nmedia=(int)PySequence_Fast_GET_SIZE(mseq.p);
        req(nmedia>0&&PySequence_Fast_GET_SIZE(lrseq.p)==nmedia&&PySequence_Fast_GET_SIZE(lwseq.p)==nmedia,"fabric widths");
        unsigned long long pipeline=as_ull(chunk_o),slotbytes=as_ull(slotbytes_o);
        int slots=(int)as_ll(slots_o);double linklat=as_double(linklat_o);
        req(pipeline>0&&slots>0,"fabric geometry");
        std::unordered_map<PyObject*,size_t> rindex;
        size_t shared=add_resource(resources,rindex,shared_o.p);
        std::vector<size_t> linkr(nmedia),linkw(nmedia);
        for(int i=0;i<nmedia;i++){
            linkr[i]=add_resource(resources,rindex,PySequence_Fast_GET_ITEM(lrseq.p,i));
            linkw[i]=add_resource(resources,rindex,PySequence_Fast_GET_ITEM(lwseq.p,i));
        }
        media.reserve(nmedia);
        for(int i=0;i<nmedia;i++){
            PyObject *mo=PySequence_Fast_GET_ITEM(mseq.p,i);
            int has=PyObject_HasAttrString(mo,"read_iops");req(has>=0,"medium type check");
            Medium m;m.obj=mo;m.ssd=has!=0;
            Obj name=attr(mo,"name"),page=attr(mo,"page_bytes"),planes=attr(mo,"planes"),
                rbw=attr(mo,"read_bandwidth_bytes_per_s"),wbw=attr(mo,"write_bandwidth_bytes_per_s"),
                rl=attr(mo,"read_page_latency_s"),wl=attr(mo,"write_page_latency_s"),
                next=attr(mo,"next_plane"),hor=attr(mo,"plane_horizon_s"),
                av=attr(mo,"plane_available_s"),bu=attr(mo,"plane_busy_s"),
                bus=attr(mo,"shared_read_write_channel");
            req(name.p&&page.p&&planes.p&&rbw.p&&wbw.p&&rl.p&&wl.p&&next.p&&hor.p&&av.p&&bu.p&&bus.p,"medium attrs");
            m.name=as_text(name);m.page=as_ll(page);m.planes=as_ll(planes);m.rbw=as_double(rbw);m.wbw=as_double(wbw);
            m.rlat=as_double(rl);m.wlat=as_double(wl);m.next=as_ll(next);m.horizon=as_double(hor);
            if(m.ssd){
                Obj ri=attr(mo,"read_iops"),wi=attr(mo,"write_iops"),mi=attr(mo,"mixed_iops"),
                    co=attr(mo,"io_coalesce_bytes"),ld=attr(mo,"last_direction"),
                    pr=attr(mo,"pending_read_until_s"),pw=attr(mo,"pending_write_until_s");
                req(ri.p&&wi.p&&mi.p&&co.p&&ld.p&&pr.p&&pw.p,"ssd attrs");
                m.read_iops=as_double(ri);m.write_iops=as_double(wi);m.mixed_iops=as_double(mi);
                m.io_coalesce=as_ull(co);m.pending_read_until=as_double(pr);m.pending_write_until=as_double(pw);
                req(m.read_iops>0&&m.write_iops>0&&m.mixed_iops>0&&m.io_coalesce>0,"ssd geometry");
                if(ld.p!=Py_None){std::string text=as_text(ld);m.last_direction=text=="read"?1:text=="write"?2:0;
                    req(m.last_direction!=0,"ssd last_direction");}
            }
            req(m.page>0&&m.planes>0&&pipeline<=(unsigned long long)m.planes*(unsigned long long)m.page,"unsupported plane geometry");
            req(slotbytes>=pipeline,"unsupported slot geometry");
            req(PyObject_GetBuffer(av.p,&m.avail,PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)==0,"plane avail buffer");
            if(PyObject_GetBuffer(bu.p,&m.busy,PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)!=0){PyBuffer_Release(&m.avail);throw std::runtime_error("plane busy buffer");}
            req(m.avail.itemsize==8&&m.busy.itemsize==8&&m.avail.len/8>=m.planes&&m.busy.len/8>=m.planes,"plane buffer shape");
            m.bus=add_resource(resources,rindex,bus.p);
            media.push_back(std::move(m));
        }
        std::vector<State> states;states.reserve(PySequence_Fast_GET_SIZE(rseq.p));
        std::vector<std::priority_queue<Pending,std::vector<Pending>,PendingCmp>> pending(nmedia);
        for(Py_ssize_t ri=0;ri<PySequence_Fast_GET_SIZE(rseq.p);ri++){
            PyObject *item=PySequence_Fast_GET_ITEM(rseq.p,ri);
            if(!PyTuple_Check(item)||PyTuple_GET_SIZE(item)<4||PyTuple_GET_SIZE(item)>7){
                for(auto&m:media){PyBuffer_Release(&m.avail);PyBuffer_Release(&m.busy);}Py_RETURN_NONE;
            }
            Py_ssize_t fields=PyTuple_GET_SIZE(item);
            // Explicit default options carry exactly the same meaning as
            // the basic tuple. Unknown plane/locality forms keep Python fallback.
            if((fields>=5 && PyTuple_GET_ITEM(item,4)!=Py_None) ||
               (fields==7 && as_text(PyTuple_GET_ITEM(item,6))!="contiguous")){
                for(auto&m:media){PyBuffer_Release(&m.avail);PyBuffer_Release(&m.busy);}Py_RETURN_NONE;
            }
            long long stack=as_ll(PyTuple_GET_ITEM(item,0));
            std::string dir=as_text(PyTuple_GET_ITEM(item,1));
            unsigned long long logical=as_ull(PyTuple_GET_ITEM(item,2));
            double ready=as_double(PyTuple_GET_ITEM(item,3));
            if(stack<0||stack>=nmedia||(dir!="read"&&dir!="write")||ready<0){
                throw std::runtime_error("invalid native transfer request");
            }
            State s;s.stack=(int)stack;s.read=dir=="read";s.logical=logical;s.ready=s.completion=ready;
            unsigned long long rem=logical;
            while(rem){
                unsigned long long c=std::min(rem,pipeline);
                unsigned long long pages=(c+(unsigned long long)media[stack].page-1)/(unsigned long long)media[stack].page;
                unsigned long long physical=pages*(unsigned long long)media[stack].page;
                req(physical<=slotbytes,"native physical chunk exceeds staging slot");
                s.chunks.push_back({c,physical});rem-=c;
            }
            if(fields>=6 && PyTuple_GET_ITEM(item,5)!=Py_None){
                unsigned long long physical_total=as_ull(PyTuple_GET_ITEM(item,5));
                unsigned long long page=(unsigned long long)media[stack].page;
                unsigned long long base_pages=0;
                for(const auto &ch:s.chunks)base_pages+=ch.physical/page;
                // Reject before scheduling: fallback performs the reference's
                // validation / finite-slot repartition for unsupported cases.
                if(physical_total%page || physical_total<logical ||
                   physical_total/page<base_pages){
                    for(auto&m:media){PyBuffer_Release(&m.avail);PyBuffer_Release(&m.busy);}Py_RETURN_NONE;
                }
                unsigned long long extra_pages=physical_total/page-base_pages;
                unsigned long long consumed=0;
                for(auto &ch:s.chunks){
                    unsigned long long before=logical?(unsigned __int128)extra_pages*consumed/logical:0;
                    consumed+=ch.logical;
                    unsigned long long after=logical?(unsigned __int128)extra_pages*consumed/logical:0;
                    ch.physical+=(after-before)*page;
                    if(ch.physical>slotbytes){
                        for(auto&m:media){PyBuffer_Release(&m.avail);PyBuffer_Release(&m.busy);}Py_RETURN_NONE;
                    }
                }
            }
            int id=(int)states.size();states.push_back(std::move(s));
            for(int ci=0;ci<(int)states.back().chunks.size();ci++)pending[stack].push({ready,id,ci});
        }
        std::vector<int> inflight(nmedia,0);std::priority_queue<Event,std::vector<Event>,EventCmp> heap;long long sequence=0;
        auto push=[&](double ready,int r,int c,int stage){heap.push({ready,++sequence,r,c,stage});};
        auto seed=[&](int stack,double ready){
            while(!pending[stack].empty()&&inflight[stack]<slots){
                auto p=pending[stack].top();pending[stack].pop();inflight[stack]++;
                push(std::max(ready,p.ready),p.req,p.chunk,0);
            }
        };
        for(int st=0;st<nmedia;st++)seed(st,0.0);
        while(!heap.empty()){
            Event e=heap.top();heap.pop();State&s=states[e.req];Medium&m=media[s.stack];Chunk ch=s.chunks[e.chunk];
            std::string dir=s.read?"read":"write";ReservationV rv;
            if(s.read){
                if(e.stage==0)rv=reserve_plane(m,e.ready,ch.logical,ch.physical,dir);
                else if(e.stage==1){
                    Resource&r=resources[m.bus];
                    rv=reserve_media_bus(m,r,e.ready,ch.logical,ch.physical,dir);s.physical+=rv.physical;
                }else if(e.stage==2){
                    Resource&r=resources[linkr[s.stack]];double dur=(double)ch.logical/r.bw+r.lat;
                    rv=reserve_serial(r,e.ready,dur,ch.logical,ch.logical,dir);
                }else{
                    Resource&r=resources[shared];double dur=(double)ch.logical/r.bw+r.lat;
                    rv=reserve_serial(r,e.ready,dur,ch.logical,ch.logical,dir);
                }
            }else{
                if(e.stage==0){
                    Resource&r=resources[shared];double dur=(double)ch.logical/r.bw+r.lat;
                    rv=reserve_serial(r,e.ready,dur,ch.logical,ch.logical,dir);
                }else if(e.stage==1){
                    Resource&r=resources[linkw[s.stack]];double dur=(double)ch.logical/r.bw+r.lat;
                    rv=reserve_serial(r,e.ready,dur,ch.logical,ch.logical,dir);
                }else if(e.stage==2){
                    Resource&r=resources[m.bus];
                    rv=reserve_media_bus(m,r,e.ready,ch.logical,ch.physical,dir);s.physical+=rv.physical;
                }else rv=reserve_plane(m,e.ready,ch.logical,ch.physical,dir);
            }
            add_agg(s,rv);
            if(e.stage<3){
                double propagation=(e.stage==(s.read?2:1))?linklat:0.0;
                push(rv.end+propagation,e.req,e.chunk,e.stage+1);
            }else{
                if(rv.end>s.completion)s.completion=rv.end;
                inflight[s.stack]--;seed(s.stack,rv.end);
            }
        }
        for(auto&r:resources)publish_resource(r);
        for(auto&m:media){
            set_ll(m.obj,"next_plane",m.next);set_double(m.obj,"plane_horizon_s",m.horizon);
            if(m.ssd){
                set_double(m.obj,"pending_read_until_s",m.pending_read_until);
                set_double(m.obj,"pending_write_until_s",m.pending_write_until);
                PyObject *v=m.last_direction==0?Py_None:PyUnicode_FromString(m.last_direction==1?"read":"write");
                if(m.last_direction==0)Py_INCREF(v);
                req(v&&PyObject_SetAttrString(m.obj,"last_direction",v)==0,"set ssd last_direction");
                Py_DECREF(v);
            }
        }
        Obj mod(PyImport_ImportModule("TokenSim.hardware.memory_fabric"));req(mod.p,"import memory_fabric");
        Obj aggcls(PyObject_GetAttrString(mod.p,"AggregateReservation"));req(aggcls.p,"AggregateReservation");
        Obj transfercls(PyObject_GetAttrString(mod.p,"Transfer"));req(transfercls.p,"Transfer");
        Obj out(PyList_New(states.size()));req(out.p,"result list");
        for(size_t i=0;i<states.size();i++){
            State&s=states[i];Obj reservations(PyTuple_New(s.agg.size()));req(reservations.p,"reservation tuple");
            for(size_t j=0;j<s.agg.size();j++){
                Agg&a=s.agg[j];
                Obj item(PyObject_CallFunction(aggcls.p,"ssKKdd",a.resource.c_str(),a.direction.c_str(),
                                              a.logical,a.physical,a.wait,a.busy));
                req(item.p,"AggregateReservation ctor");PyTuple_SET_ITEM(reservations.p,j,item.release());
            }
            unsigned long long pages=s.physical/(unsigned long long)media[s.stack].page;
            Obj transfer(PyObject_CallFunction(transfercls.p,"sKKKdO",s.read?"read":"write",
                                               s.logical,s.physical,pages,s.completion,reservations.p));
            req(transfer.p,"Transfer ctor");PyList_SET_ITEM(out.p,i,transfer.release());
        }
        for(auto&m:media){PyBuffer_Release(&m.avail);PyBuffer_Release(&m.busy);m.avail.obj=nullptr;m.busy.obj=nullptr;}
        return out.release();
    }catch(const std::exception&e){
        for(auto&m:media){if(m.avail.obj)PyBuffer_Release(&m.avail);if(m.busy.obj)PyBuffer_Release(&m.busy);}
        if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;
    }
}
static PyMethodDef methods[]={{"schedule",schedule,METH_VARARGS,"Exact native HBF/SSD aggregate scheduling including default options and bounded page overrides."},{nullptr,nullptr,0,nullptr}};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_fabric_scheduler",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__fabric_scheduler(){return PyModule_Create(&module);}
