#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
struct Obj {
    PyObject *p;
    explicit Obj(PyObject *v=nullptr):p(v){}
    ~Obj(){Py_XDECREF(p);}
    Obj(const Obj&)=delete;
    Obj& operator=(const Obj&)=delete;
    operator PyObject*() const{return p;}
    PyObject* release(){auto *v=p;p=nullptr;return v;}
};
void require(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
Obj attr(PyObject *o,const char *name){return Obj(PyObject_GetAttrString(o,name));}
double number(PyObject *o){double x=PyFloat_AsDouble(o);require(!PyErr_Occurred(),"expected numeric value");return x;}
uint64_t integer(PyObject *o){auto x=PyLong_AsUnsignedLongLong(o);require(!PyErr_Occurred(),"expected nonnegative integer");return x;}
std::string text(PyObject *o){const char *s=PyUnicode_AsUTF8(o);require(s,"expected string");return s;}
void set_double(PyObject *o,const char *name,double v){Obj x(PyFloat_FromDouble(v));require(x.p&&PyObject_SetAttrString(o,name,x)==0,"set scalar");}
void add_attribute(PyObject *o,const char *name,long long n){Obj old=attr(o,name);require(old.p,"missing integer attribute");auto v=PyLong_AsLongLong(old);require(!PyErr_Occurred(),"integer attribute");Obj x(PyLong_FromLongLong(v+n));require(x.p&&PyObject_SetAttrString(o,name,x)==0,"add integer attribute");}
void add_dict_int(PyObject *d,const char *key,uint64_t n){PyObject *old=PyDict_GetItemString(d,key);require(old,"missing integer counter");Obj x(PyLong_FromUnsignedLongLong(n));Obj sum(PyNumber_Add(old,x));require(sum.p&&PyDict_SetItemString(d,key,sum)==0,"integer counter");}
void add_dict_float(PyObject *d,const char *key,double n){PyObject *old=PyDict_GetItemString(d,key);require(old,"missing float counter");Obj x(PyFloat_FromDouble(n));Obj sum(PyNumber_Add(old,x));require(sum.p&&PyDict_SetItemString(d,key,sum)==0,"float counter");}
struct Buffer {
    Py_buffer v{};
    Buffer(PyObject *o,bool write){require(PyObject_GetBuffer(o,&v,PyBUF_C_CONTIGUOUS|(write?PyBUF_WRITABLE:0))==0,"counter buffer");require(v.itemsize==8,"counter width");}
    ~Buffer(){if(v.obj)PyBuffer_Release(&v);}
    Buffer(const Buffer&)=delete;
};
struct Row {
    std::string kind,tensor;
    std::vector<std::string> ids;
    std::array<uint64_t,4> bytes{};
    double wait=0,busy=0;
};
struct SSD {long index;std::string direction;std::vector<std::string> fields;};
struct Stage {
    std::vector<std::pair<size_t,double>> floats;
    std::vector<std::pair<size_t,uint64_t>> ints;
    std::vector<Row> rows;
    std::vector<SSD> ssd;
    std::array<uint64_t,4> traffic{};
    double horizon=0,completion=0;
};
struct Plan {std::vector<Stage> stages;};
void destroy_plan(PyObject *cap){delete static_cast<Plan*>(PyCapsule_GetPointer(cap,"TokenSim.WavePlan.v1"));}
std::string row_identity(const std::string &kind,const std::string &tensor){return kind+"\x1f"+tensor;}
void merge_row(Row &to,const Row &from){
    for(const auto &id:from.ids)if(std::find(to.ids.begin(),to.ids.end(),id)==to.ids.end())to.ids.push_back(id);
    for(int k=0;k<4;k++)to.bytes[k]+=from.bytes[k];
    to.wait+=from.wait;to.busy+=from.busy;
}
Obj transfer_key(PyObject *items){
    Obj seq(PySequence_Fast(items,"transfers"));require(seq.p,"transfer sequence");
    Py_ssize_t n=PySequence_Fast_GET_SIZE(seq.p);Obj inner(PyTuple_New(n));require(inner.p,"transfer key allocation");
    for(Py_ssize_t i=0;i<n;i++){
        PyObject *item=PySequence_Fast_GET_ITEM(seq.p,i);
        Obj t(Py_BuildValue("(OOOd)",PyTuple_GET_ITEM(item,0),PyTuple_GET_ITEM(item,1),PyTuple_GET_ITEM(item,2),0.0));
        require(t.p,"transfer tuple");PyTuple_SET_ITEM(inner.p,i,t.release());
    }
    return Obj(Py_BuildValue("(sO)","transfer",inner.p));
}
Stage capture_stage(PyObject *m,PyObject *effect,PyObject *classes){
    Stage s;
    Obj fd=attr(effect,"float_delta"),id=attr(effect,"int_delta");require(fd.p&&id.p,"effect deltas");
    Buffer f(fd,false),i(id,false);
    for(size_t n=0;n<size_t(f.v.len/8);n++){double value=static_cast<double*>(f.v.buf)[n];if(value!=0)s.floats.emplace_back(n,value);}
    for(size_t n=0;n<size_t(i.v.len/8);n++){uint64_t value=static_cast<uint64_t*>(i.v.buf)[n];if(value)s.ints.emplace_back(n,value);}
    Obj h=attr(effect,"horizon"),done=attr(effect,"completions"),transfers=attr(effect,"transfers"),ssds=attr(effect,"ssd");require(h.p&&done.p&&transfers.p&&ssds.p,"effect shape");
    s.horizon=number(h);for(Py_ssize_t j=0;j<PyTuple_GET_SIZE(done.p);j++)s.completion=std::max(s.completion,number(PyTuple_GET_ITEM(done.p,j)));
    std::unordered_map<std::string,size_t> index;
    for(Py_ssize_t j=0;j<PyTuple_GET_SIZE(transfers.p);j++){
        PyObject *t=PyTuple_GET_ITEM(transfers.p,j);Obj tensor(PySequence_GetItem(classes,j));require(tensor.p,"transfer class");
        int direction=text(PyTuple_GET_ITEM(t,0))=="read"?0:1;
        s.traffic[direction]+=integer(PyTuple_GET_ITEM(t,2));s.traffic[direction+2]+=integer(PyTuple_GET_ITEM(t,1));
        PyObject *reservations=PyTuple_GET_ITEM(t,4);
        for(Py_ssize_t k=0;k<PyTuple_GET_SIZE(reservations);k++){
            PyObject *r=PyTuple_GET_ITEM(reservations,k);
            Obj resource=attr(r,"resource"),kind(PyObject_CallMethod(m,"_resource_kind","O",resource.p));require(resource.p&&kind.p,"resource class");
            std::string ks=text(kind),ts=text(tensor),key=row_identity(ks,ts);
            auto it=index.find(key);size_t at;
            if(it==index.end()){at=s.rows.size();index[key]=at;Row row;row.kind=ks;row.tensor=ts;s.rows.push_back(std::move(row));}else at=it->second;
            Row &row=s.rows[at];std::string rid=text(resource);if(std::find(row.ids.begin(),row.ids.end(),rid)==row.ids.end())row.ids.push_back(rid);
            Obj dir=attr(r,"direction"),logical=attr(r,"logical_bytes"),physical=attr(r,"physical_bytes"),wait=attr(r,"queue_wait_s"),busy=attr(r,"busy_s");require(dir.p&&logical.p&&physical.p&&wait.p&&busy.p,"reservation fields");
            int d=text(dir)=="read"?0:1;row.bytes[d]+=integer(logical);row.bytes[d+2]+=integer(physical);row.wait+=number(wait);row.busy+=number(busy);
        }
    }
    for(Py_ssize_t j=0;j<PyTuple_GET_SIZE(ssds.p);j++){
        PyObject *r=PyTuple_GET_ITEM(ssds.p,j);SSD entry;entry.index=PyLong_AsLong(PyTuple_GET_ITEM(r,0));entry.direction=text(PyTuple_GET_ITEM(r,1));
        PyObject *fields=PyTuple_GET_ITEM(r,2);for(Py_ssize_t k=0;k<PyTuple_GET_SIZE(fields);k++)entry.fields.push_back(text(PyTuple_GET_ITEM(fields,k)));s.ssd.push_back(std::move(entry));
    }
    return s;
}
std::unique_ptr<Plan> capture_plan(PyObject *m,PyObject *f,PyObject *reads,PyObject *writes,PyObject *classes,PyObject *tensor,bool serial){
    Obj effects=attr(f,"_effects");require(effects.p,"effect cache");auto plan=std::make_unique<Plan>();
    if(PySequence_Size(writes)>0){
        if(serial){
            for(Py_ssize_t j=0;j<PySequence_Size(writes);j++){
                Obj item(PySequence_GetItem(writes,j)),cls(PySequence_GetItem(classes,j));require(item.p&&cls.p,"writeback item");
                Obj one(PyTuple_Pack(1,item.p)),names(PyTuple_Pack(1,cls.p));require(one.p&&names.p,"serial writeback");
                Obj key=transfer_key(one);PyObject *effect=PyDict_GetItemWithError(effects,key);if(!effect)return nullptr;plan->stages.push_back(capture_stage(m,effect,names));
            }
        }else{Obj key=transfer_key(writes);PyObject *effect=PyDict_GetItemWithError(effects,key);if(!effect)return nullptr;plan->stages.push_back(capture_stage(m,effect,classes));}
    }
    Py_ssize_t n=PySequence_Size(reads);
    if(n>0){Obj key=transfer_key(reads);PyObject *effect=PyDict_GetItemWithError(effects,key);if(!effect)return nullptr;Obj names(PyTuple_New(n));require(names.p,"classes tuple");for(Py_ssize_t i=0;i<n;i++){Py_INCREF(tensor);PyTuple_SET_ITEM(names.p,i,tensor);}plan->stages.push_back(capture_stage(m,effect,names));}
    return plan;
}
struct Frame {
    PyObject *m;
    Obj fabric,af,ai,stats,rows,seen,cache,geometry;
    Buffer bf,bi;
    double horizon,bandwidth,bus_latency;
    size_t primary_index;
    std::string primary_resource,primary_kind;
    std::array<uint64_t,4> traffic{};
    std::vector<Row> pending;
    std::unordered_map<std::string,size_t> row_index;
    std::unordered_map<long,SSD> ssd;
    long long calls=0,periods=0;
    bool dirty=false;
    Frame(PyObject *memory):m(memory),fabric(attr(m,"fabric")),af(attr(fabric,"_acc_f")),ai(attr(fabric,"_acc_i")),stats(attr(m,"stats")),rows(attr(m,"_step_resources")),seen(attr(m,"_step_resource_seen")),cache(attr(m,"_compiled_wave_plans")),geometry(attr(m,"_compiled_wave_geometry")),bf(af,true),bi(ai,true){
        require(stats.p&&rows.p&&seen.p&&cache.p&&geometry.p,"executor state");
        Obj h=attr(fabric,"_horizon");require(h.p,"horizon");horizon=number(h);
        primary_index=PyLong_AsSize_t(PyTuple_GET_ITEM(geometry.p,0));
        bandwidth=number(PyTuple_GET_ITEM(geometry.p,1));bus_latency=number(PyTuple_GET_ITEM(geometry.p,2));
        primary_resource=text(PyTuple_GET_ITEM(geometry.p,3));primary_kind=text(PyTuple_GET_ITEM(geometry.p,4));
        require(primary_index!=size_t(-1)&&2*primary_index+1<size_t(bf.v.len/8)&&3*primary_index+2<size_t(bi.v.len/8)&&bandwidth>0,"primary index");
    }
    void prepare_row(const Row &r){
        Obj key(Py_BuildValue("(ss)",r.kind.c_str(),r.tensor.c_str()));require(key.p,"row key");
        PyObject *target=PyDict_GetItemWithError(rows,key),*members=PyDict_GetItemWithError(seen,key);
        if(!target){Obj fresh(PyObject_CallMethod(m,"_new_resource_row","ss",r.kind.c_str(),r.tensor.c_str()));Obj ids(PySet_New(nullptr));require(fresh.p&&ids.p&&PyDict_SetItem(rows,key,fresh)==0&&PyDict_SetItem(seen,key,ids)==0,"new row");target=PyDict_GetItemWithError(rows,key);members=PyDict_GetItemWithError(seen,key);}
        require(target&&members,"row state");PyObject *ids=PyDict_GetItemString(target,"resource_ids");require(ids,"resource list");
        for(const auto &id:r.ids){Obj value(PyUnicode_FromString(id.c_str()));int has=PySet_Contains(members,value);require(has>=0,"member set");if(!has)require(PySet_Add(members,value)==0&&PyList_Append(ids,value)==0,"resource order");}
    }
    void row(const Row &r){
        auto key=row_identity(r.kind,r.tensor);auto it=row_index.find(key);
        if(it==row_index.end()){prepare_row(r);row_index[key]=pending.size();pending.push_back(r);}
        else {
            bool new_id=false;for(const auto &id:r.ids)if(std::find(pending[it->second].ids.begin(),pending[it->second].ids.end(),id)==pending[it->second].ids.end()){new_id=true;break;}
            if(new_id)prepare_row(r);merge_row(pending[it->second],r);
        }
    }
    void publish(){
        if(dirty){set_double(fabric,"_horizon",horizon);require(PyObject_SetAttrString(fabric,"_lazy_dirty",Py_True)==0,"lazy flag");}
        // Direction state is immediately visible even when counters are deferred.
        if(!ssd.empty()){Obj out=attr(fabric,"_lazy_ssd");require(out.p,"ssd state");for(const auto &[index,item]:ssd){Obj fields(PyTuple_New(item.fields.size()));for(size_t i=0;i<item.fields.size();i++){PyObject *v=PyUnicode_FromString(item.fields[i].c_str());require(v,"ssd field");PyTuple_SET_ITEM(fields.p,i,v);}Obj key(PyLong_FromLong(index)),value(Py_BuildValue("(sO)",item.direction.c_str(),fields.p));require(value.p&&PyDict_SetItem(out,key,value)==0,"ssd metadata");}ssd.clear();}
        if(calls){add_attribute(fabric,"static_queue0_calls",calls);calls=0;}if(periods){add_attribute(fabric,"periodic_unit_count",periods);periods=0;}dirty=false;
    }
    void stage(const Stage &s,double ready){
        for(auto [i,v]:s.floats){require(i<size_t(bf.v.len/8),"float index");static_cast<double*>(bf.v.buf)[i]+=v;}
        for(auto [i,v]:s.ints){require(i<size_t(bi.v.len/8),"integer index");static_cast<uint64_t*>(bi.v.buf)[i]+=v;}
        for(const auto &r:s.rows)row(r);for(int i=0;i<4;i++)traffic[i]+=s.traffic[i];for(const auto &entry:s.ssd)ssd[entry.index]=entry;
        horizon=std::max(horizon,ready+s.horizon);calls++;dirty=true;
    }
    double consume(PyObject *consume,double cursor){
        if(consume==Py_None)return cursor;
        double budget=number(PyTuple_GET_ITEM(consume,0));uint64_t bytes=integer(PyTuple_GET_ITEM(consume,2));
        if(!bytes)return cursor+budget;
        double service=bytes/bandwidth+bus_latency;
        static_cast<double*>(bf.v.buf)[2*primary_index]+=service;
        static_cast<uint64_t*>(bi.v.buf)[3*primary_index]+=bytes;static_cast<uint64_t*>(bi.v.buf)[3*primary_index+1]+=bytes;static_cast<uint64_t*>(bi.v.buf)[3*primary_index+2]++;
        Row r;r.kind=primary_kind;r.tensor=text(PyTuple_GET_ITEM(consume,1));r.ids.push_back(primary_resource);r.bytes[0]=r.bytes[2]=bytes;r.busy=service;row(r);
        horizon=std::max(horizon,cursor+service);dirty=true;return std::max(cursor+service,cursor+budget);
    }
    void flush(){
        publish();
        const char *names[]={"physical_page_read_bytes","physical_page_write_bytes","h2f_read_bytes","h2f_write_bytes"};
        for(int i=0;i<4;i++)if(traffic[i]){add_dict_int(stats,names[i],traffic[i]);traffic[i]=0;}
        const char *fields[]={"logical_read_bytes","logical_write_bytes","physical_read_bytes","physical_write_bytes"};
        for(const auto &r:pending){
            Obj key(Py_BuildValue("(ss)",r.kind.c_str(),r.tensor.c_str()));require(key.p,"row key");PyObject *target=PyDict_GetItemWithError(rows,key);require(target,"prepared row");
            for(int i=0;i<4;i++)add_dict_int(target,fields[i],r.bytes[i]);add_dict_float(target,"queue_wait_s",r.wait);add_dict_float(target,"service_busy_s",r.busy);
        }
        pending.clear();row_index.clear();
    }
    void refresh(){Obj h=attr(fabric,"_horizon");require(h.p,"fabric horizon");horizon=number(h);}
};
void destroy_frame(PyObject *cap){delete static_cast<Frame*>(PyCapsule_GetPointer(cap,"TokenSim.WaveFrame.v1"));}
PyObject *flush_frame(PyObject*,PyObject *args){
    PyObject *m;int finish=0;if(!PyArg_ParseTuple(args,"O|p",&m,&finish))return nullptr;
    try{
        Obj cap=attr(m,"_compiled_frame");require(cap.p,"frame attribute");
        if(cap.p!=Py_None){auto *frame=static_cast<Frame*>(PyCapsule_GetPointer(cap,"TokenSim.WaveFrame.v1"));require(frame,"frame capsule");frame->refresh();frame->flush();}
        if(finish){require(PyObject_SetAttrString(m,"_compiled_frame",Py_None)==0,"clear frame");require(PyObject_SetAttrString(m,"_compiled_defer_rows",Py_False)==0,"clear deferred flag");}
        Py_RETURN_NONE;
    }catch(const std::exception &e){if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;}
}
PyObject *execute(PyObject*,PyObject *args){
    PyObject *m,*units;double cursor;int count_weights=1,serial_writes=0;
    if(!PyArg_ParseTuple(args,"OOd|pp",&m,&units,&cursor,&count_weights,&serial_writes))return nullptr;
    try{
        Obj deferred=attr(m,"_compiled_defer_rows"),cap=attr(m,"_compiled_frame");require(deferred.p&&cap.p,"deferred state");bool defer=PyObject_IsTrue(deferred.p);
        std::unique_ptr<Frame> temporary;
        Frame *ptr=nullptr;
        if(defer){
            if(cap.p==Py_None){Obj fresh(PyCapsule_New(new Frame(m),"TokenSim.WaveFrame.v1",destroy_frame));require(fresh.p&&PyObject_SetAttrString(m,"_compiled_frame",fresh)==0,"new frame");Py_DECREF(cap.p);cap.p=fresh.release();}
            ptr=static_cast<Frame*>(PyCapsule_GetPointer(cap.p,"TokenSim.WaveFrame.v1"));require(ptr,"deferred frame");
        }else{temporary=std::make_unique<Frame>(m);ptr=temporary.get();}
        Frame &frame=*ptr;frame.refresh();
        Obj current=attr(m,"_step_resources");require(current.p==frame.rows.p,"step resources replaced with an active frame");
        bool empty_tiles=true;
        for(Py_ssize_t i=0;i<PySequence_Size(units);i++){
            Obj unit(PySequence_GetItem(units,i));require(unit.p,"wave unit");
            if(PySequence_Size(PyTuple_GET_ITEM(unit.p,0))!=0){empty_tiles=false;break;}
        }
        Obj phases;
        if(empty_tiles){
            // HBM-resident model: no cache admission, no indexed-cache hooks.
            Obj empty(PyTuple_New(0)),phase(PyTuple_Pack(3,empty.p,empty.p,empty.p));
            phases.p=PyList_New(PySequence_Size(units));require(phases.p&&phase.p,"empty phases");
            for(Py_ssize_t i=0;i<PySequence_Size(units);i++){Py_INCREF(phase.p);PyList_SET_ITEM(phases.p,i,phase.p);}
        }else{
            Obj native=attr(m,"_cpu_kernels"),fn=attr(native,"cache_phases");
            phases.p=PyObject_CallFunctionObjArgs(fn,m,units,count_weights?Py_True:Py_False,nullptr);
        }
        require(phases.p,"ordered cache phases");
        add_attribute(m,"_cpu_cache_batches",1);
        PyObject *previous=nullptr;Obj previous_owner;
        long long hits=0,misses=0;
        for(Py_ssize_t i=0;i<PySequence_Size(units);i++){
            Obj unit(PySequence_GetItem(units,i)),phase(PySequence_GetItem(phases,i));require(unit.p&&phase.p,"wave sequence");
            PyObject *tensor=PyTuple_GET_ITEM(unit.p,1),*consume=PyTuple_GET_ITEM(unit.p,2),*reads=PyTuple_GET_ITEM(phase.p,0),*writes=PyTuple_GET_ITEM(phase.p,1),*classes=PyTuple_GET_ITEM(phase.p,2);
            Obj rt(PySequence_Tuple(reads)),wt(PySequence_Tuple(writes)),ct(PySequence_Tuple(classes));require(rt.p&&wt.p&&ct.p,"phase tuples");
            Obj key(PyTuple_Pack(5,rt.p,wt.p,ct.p,tensor,serial_writes?Py_True:Py_False));require(key.p,"compiled shape");
            bool repeated=false;
            Obj signature(PyTuple_Pack(3,rt.p,tensor,consume));require(signature.p,"run signature");
            if(PyTuple_GET_SIZE(wt.p)==0){if(previous){int same=PyObject_RichCompareBool(previous,signature,Py_EQ);require(same>=0,"signature equality");repeated=same!=0;}Py_XDECREF(previous_owner.p);previous_owner.p=signature.release();previous=previous_owner.p;}else{Py_CLEAR(previous_owner.p);previous=nullptr;}
            if(repeated){frame.periods++;if(PyTuple_GET_SIZE(rt.p)>0)frame.calls--;}
            PyObject *capsule=PyDict_GetItemWithError(frame.cache,key);
            if(capsule){
                auto *plan=static_cast<Plan*>(PyCapsule_GetPointer(capsule,"TokenSim.WavePlan.v1"));require(plan,"compiled wave plan");
                for(const auto &stage:plan->stages){frame.stage(stage,cursor);cursor+=stage.completion;}
                cursor=frame.consume(consume,cursor);hits++;
            }else{
                require(!PyErr_Occurred(),"plan lookup");frame.flush();
                Obj empty(PyTuple_New(0));require(empty.p,"empty wave");
                if(serial_writes){
                    for(Py_ssize_t j=0;j<PySequence_Size(writes);j++){
                        Obj item(PySequence_GetItem(writes,j)),cls(PySequence_GetItem(classes,j));require(item.p&&cls.p,"serial victim");
                        Obj one(PyTuple_Pack(1,item.p)),names(PyTuple_Pack(1,cls.p));require(one.p&&names.p,"serial victim arguments");
                        Obj out(PyObject_CallMethod(m,"_wave_fabric_phase","OOOdO",empty.p,one.p,names.p,cursor,tensor));require(out.p,"serial writeback fallback");cursor=number(out);
                    }
                }
                Obj out(PyObject_CallMethod(m,"_wave_fabric_phase","OOOdO",reads,serial_writes?empty.p:writes,classes,cursor,tensor));require(out.p,"exact transfer fallback");cursor=number(out);
                // Capture transfer effects before a primary miss can evict them.
                auto plan=capture_plan(m,frame.fabric,reads,writes,classes,tensor,serial_writes);
                frame.refresh();cursor=frame.consume(consume,cursor);frame.flush();
                if(plan){Obj cap(PyCapsule_New(plan.release(),"TokenSim.WavePlan.v1",destroy_plan));require(cap.p,"plan capsule");if(PyDict_Size(frame.cache)>=32768)PyDict_Clear(frame.cache);require(PyDict_SetItem(frame.cache,key,cap)==0,"cache compiled plan");}misses++;
            }
        }
        if(defer)frame.publish();else frame.flush();add_attribute(m,"_compiled_wave_hits",hits);add_attribute(m,"_compiled_wave_misses",misses);return PyFloat_FromDouble(cursor);
    }catch(const std::exception &e){if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,e.what());return nullptr;}
}
PyMethodDef methods[]={{"flush",flush_frame,METH_VARARGS,"Publish additive counters at an observation boundary."},{"execute",execute,METH_VARARGS,"Ordered finite cache phases and compiled exact wave service."},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_wave_executor",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__wave_executor(){return PyModule_Create(&module);}
