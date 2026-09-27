#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
/* The GIL is deliberately retained: each simulation is one process/thread. */
enum {ENTRIES,HITS,MISSES,STATS,ROWS,SEEN,KINDCACHE,RESOURCE,DIRECTION,LOGICAL,PHYSICAL,WAIT,BUSY,LREAD,LWRITE,PREAD,PWRITE,SERVICE,RIDS,CACHES,CALLBACK,DIRTY,KEY,BYTES,VALID,KEYS,LWEIGHT,LEXPERT,CHITS,CMISSES,DWRITE,CAPACITY,OCCUPANCY,PEAK,DIRTYEVICTIONS,NAMES};
static PyObject *nm[NAMES], *read_s, *write_s, *expert_s, *kv_s;
static const char *ns[NAMES]={"entries","hits","misses","stats","_step_resources","_step_resource_seen","_resource_kind_cache","resource","direction","logical_bytes","physical_bytes","queue_wait_s","busy_s","logical_read_bytes","logical_write_bytes","physical_read_bytes","physical_write_bytes","service_busy_s","resource_ids","caches","on_entry_change","dirty","key","bytes","kv_valid_tokens","kv_keys_by_request","logical_weight_read_bytes","logical_expert_weight_read_bytes","cache_hits","cache_misses","dirty_writebacks","capacity_bytes","occupancy_bytes","peak_bytes","dirty_evictions"};
#define GET(o,k) PyObject_GetAttr((o),nm[k])
static int add_value(PyObject *d,int k,PyObject *v){PyObject *old=PyDict_GetItemWithError(d,nm[k]);if(!old){if(!PyErr_Occurred())PyErr_SetString(PyExc_KeyError,ns[k]);return -1;}PyObject *sum=PyNumber_Add(old,v);if(!sum)return -1;int ret=PyDict_SetItem(d,nm[k],sum);Py_DECREF(sum);return ret;}
static int add_count(PyObject *d,int k,unsigned long long v){PyObject *x=PyLong_FromUnsignedLongLong(v);if(!x)return -1;int ret=add_value(d,k,x);Py_DECREF(x);return ret;}
static int attr_count(PyObject *o,int k,unsigned long long v){PyObject *old=GET(o,k),*x=PyLong_FromUnsignedLongLong(v),*sum=NULL;int ret=-1;if(old&&x)sum=PyNumber_Add(old,x);if(sum)ret=PyObject_SetAttr(o,nm[k],sum);Py_XDECREF(old);Py_XDECREF(x);Py_XDECREF(sum);return ret;}

static PyObject *record(PyObject *self,PyObject *args){
 PyObject *m,*reservations,*tensor;if(!PyArg_ParseTuple(args,"OOO",&m,&reservations,&tensor))return NULL;
 PyObject *seq=PySequence_Fast(reservations,"reservations must be a sequence");if(!seq)return NULL;
 if(PySequence_Fast_GET_SIZE(seq)==0){Py_DECREF(seq);Py_RETURN_NONE;}
 PyObject *rows=GET(m,ROWS),*seen=GET(m,SEEN),*kinds=GET(m,KINDCACHE),*kindfn=PyObject_GetAttrString(m,"_resource_kind"),*rowfn=PyObject_GetAttrString(m,"_new_resource_row");
 if(!rows||!seen||!kinds||!kindfn||!rowfn)goto error;
 for(Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(seq);i++){
  PyObject *res=PySequence_Fast_GET_ITEM(seq,i),*resource=GET(res,RESOURCE),*kind=NULL,*key=NULL,*row=NULL,*set=NULL,*value=NULL,*direction=NULL;
  if(!resource)goto item_error;
  kind=PyDict_GetItemWithError(kinds,resource);Py_XINCREF(kind);
  if(!kind){if(PyErr_Occurred())goto item_error;kind=PyObject_CallOneArg(kindfn,resource);if(!kind||PyDict_SetItem(kinds,resource,kind)<0)goto item_error;}
  key=PyTuple_Pack(2,kind,tensor);if(!key)goto item_error;
  row=PyDict_GetItemWithError(rows,key);Py_XINCREF(row);
  if(!row){if(PyErr_Occurred())goto item_error;row=PyObject_CallFunctionObjArgs(rowfn,kind,tensor,NULL);set=PySet_New(NULL);if(!row||!set||PyDict_SetItem(rows,key,row)<0||PyDict_SetItem(seen,key,set)<0)goto item_error;}
  else {set=PyDict_GetItemWithError(seen,key);Py_XINCREF(set);if(!set)goto item_error;}
  int has=PySet_Contains(set,resource);if(has<0)goto item_error;
  if(!has){PyObject *ids=PyDict_GetItemWithError(row,nm[RIDS]);if(!ids||PySet_Add(set,resource)<0||PyList_Append(ids,resource)<0)goto item_error;}
  direction=GET(res,DIRECTION);if(!direction)goto item_error;int isread=PyObject_RichCompareBool(direction,read_s,Py_EQ);if(isread<0)goto item_error;
  value=GET(res,LOGICAL);if(!value||add_value(row,isread?LREAD:LWRITE,value)<0)goto item_error;Py_CLEAR(value);
  value=GET(res,PHYSICAL);if(!value||add_value(row,isread?PREAD:PWRITE,value)<0)goto item_error;Py_CLEAR(value);
  value=GET(res,WAIT);if(!value||add_value(row,WAIT,value)<0)goto item_error;Py_CLEAR(value);
  value=GET(res,BUSY);if(!value||add_value(row,SERVICE,value)<0)goto item_error;
  Py_XDECREF(value);Py_DECREF(direction);Py_DECREF(resource);Py_DECREF(kind);Py_DECREF(key);Py_DECREF(row);Py_DECREF(set);continue;
 item_error:Py_XDECREF(value);Py_XDECREF(direction);Py_XDECREF(resource);Py_XDECREF(kind);Py_XDECREF(key);Py_XDECREF(row);Py_XDECREF(set);goto error;
 }
 Py_DECREF(seq);Py_DECREF(rows);Py_DECREF(seen);Py_DECREF(kinds);Py_DECREF(kindfn);Py_DECREF(rowfn);Py_RETURN_NONE;
 error:Py_DECREF(seq);Py_XDECREF(rows);Py_XDECREF(seen);Py_XDECREF(kinds);Py_XDECREF(kindfn);Py_XDECREF(rowfn);return NULL;
}

static PyObject *expert_waves(PyObject *self,PyObject *args){
 PyObject *layout,*active;int stacks;if(!PyArg_ParseTuple(args,"OOi",&layout,&active,&stacks))return NULL;
 if(stacks<=0||stacks>1024){PyErr_SetString(PyExc_ValueError,"invalid stack count");return NULL;}
 PyObject *ids=PySequence_Fast(active,"active experts must be sequence"),*plan=PySequence_Fast(layout,"layout must be sequence"),*groups=PyList_New(stacks),*result=NULL;unsigned long long total=0;
 if(!ids||!plan||!groups)goto error;
 for(int s=0;s<stacks;s++){PyObject *g=PyList_New(0);if(!g)goto error;PyList_SET_ITEM(groups,s,g);}
 for(Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(ids);i++){
  Py_ssize_t id=PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(ids,i));if(id<0||id>=PySequence_Fast_GET_SIZE(plan)){PyErr_SetString(PyExc_ValueError,"expert route outside range");goto error;}
  PyObject *tile=PySequence_Fast_GET_ITEM(plan,id);int stack=(int)PyLong_AsLong(PyTuple_GET_ITEM(tile,0));unsigned long long bytes=PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(tile,2));if(PyErr_Occurred())goto error;
  if(stack<0||stack>=stacks||UINT64_MAX-total<bytes){PyErr_SetString(PyExc_OverflowError,"layout outside native range");goto error;}
  total+=bytes;if(PyList_Append(PyList_GET_ITEM(groups,stack),tile)<0)goto error;
 }
 Py_ssize_t waves=0;for(int s=0;s<stacks;s++)if(PyList_GET_SIZE(PyList_GET_ITEM(groups,s))>waves)waves=PyList_GET_SIZE(PyList_GET_ITEM(groups,s));
 result=PyTuple_New(waves);if(!result)goto error;
 for(Py_ssize_t w=0;w<waves;w++){
  int count=0;for(int s=0;s<stacks;s++)if(w<PyList_GET_SIZE(PyList_GET_ITEM(groups,s)))count++;
  PyObject *wave=PyTuple_New(count);if(!wave)goto error;unsigned long long bytes=0;int index=0;
  for(int s=0;s<stacks;s++){PyObject *g=PyList_GET_ITEM(groups,s);if(w>=PyList_GET_SIZE(g))continue;PyObject *tile=PyList_GET_ITEM(g,w);Py_INCREF(tile);PyTuple_SET_ITEM(wave,index++,tile);bytes+=PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(tile,2));}
  PyObject *pair=Py_BuildValue("(OK)",wave,bytes);Py_DECREF(wave);if(!pair)goto error;PyTuple_SET_ITEM(result,w,pair);
 }
 {PyObject *out=Py_BuildValue("(KO)",total,result);Py_DECREF(result);Py_DECREF(groups);Py_DECREF(plan);Py_DECREF(ids);return out;}
 error:Py_XDECREF(result);Py_XDECREF(groups);Py_XDECREF(plan);Py_XDECREF(ids);return NULL;
}


/* The fast weight path has no entry-change callback; keep exact FIFO eviction order. */
static PyObject *entry_type=NULL;
static PyObject *insert_weight(PyObject *cache,PyObject *entries,PyObject *pop,PyObject *fallback,PyObject *key,PyObject *size,unsigned long long bytes){
 PyObject *capobj=GET(cache,CAPACITY),*occobj=GET(cache,OCCUPANCY),*peakobj=GET(cache,PEAK),*dirty=PyList_New(0),*entry=NULL,*ret=NULL,*value=NULL;unsigned long long cap,occ,peak,evictions=0;
 if(!capobj||!occobj||!peakobj||!dirty)goto done;
 cap=PyLong_AsUnsignedLongLong(capobj);occ=PyLong_AsUnsignedLongLong(occobj);peak=PyLong_AsUnsignedLongLong(peakobj);if(PyErr_Occurred())goto done;
 if(bytes>cap){ret=PyObject_CallFunctionObjArgs(fallback,key,size,NULL);goto done;}
 while(occ>cap-bytes){
  PyObject *pair=PyObject_CallOneArg(pop,Py_False),*amount=NULL,*flag=NULL;
  if(!pair)goto done;PyObject *victim=PyTuple_GET_ITEM(pair,1);amount=GET(victim,BYTES);flag=GET(victim,DIRTY);
  if(!amount||!flag){Py_XDECREF(amount);Py_XDECREF(flag);Py_DECREF(pair);goto done;}
  unsigned long long removed=PyLong_AsUnsignedLongLong(amount);int isdirty=PyObject_IsTrue(flag);Py_DECREF(amount);Py_DECREF(flag);
  if(PyErr_Occurred()||isdirty<0){Py_DECREF(pair);goto done;}
  if(removed>occ){Py_DECREF(pair);PyErr_SetString(PyExc_ValueError,"cache occupancy underflow");goto done;}
  occ-=removed;
  if(isdirty){if(PyList_Append(dirty,victim)<0){Py_DECREF(pair);goto done;}evictions++;}
  Py_DECREF(pair);
 }
 if(!entry_type){PyObject *mod=PyImport_ImportModule("TokenSim.hardware.memory_fabric");if(!mod)goto done;entry_type=PyObject_GetAttrString(mod,"CacheEntry");Py_DECREF(mod);if(!entry_type)goto done;}
 entry=PyObject_CallFunctionObjArgs(entry_type,key,size,Py_False,NULL);if(!entry||PyObject_SetItem(entries,key,entry)<0)goto done;
 occ+=bytes;if(occ>peak)peak=occ;
 value=PyLong_FromUnsignedLongLong(occ);if(!value||PyObject_SetAttr(cache,nm[OCCUPANCY],value)<0)goto done;Py_CLEAR(value);
 value=PyLong_FromUnsignedLongLong(peak);if(!value||PyObject_SetAttr(cache,nm[PEAK],value)<0)goto done;
 if(evictions&&attr_count(cache,DIRTYEVICTIONS,evictions)<0)goto done;
 ret=PyList_AsTuple(dirty);
 done:Py_XDECREF(capobj);Py_XDECREF(occobj);Py_XDECREF(peakobj);Py_XDECREF(dirty);Py_XDECREF(entry);Py_XDECREF(value);return ret;
}

static PyObject *cache_phases(PyObject *self,PyObject *args){
 PyObject *m,*units;if(!PyArg_ParseTuple(args,"OO",&m,&units))return NULL;
 PyObject *caches=GET(m,CACHES),*stats=GET(m,STATS),*near=PyObject_GetAttrString(m,"_record_near_occupancy"),*seq=PySequence_Fast(units,"units must be sequence"),*out=NULL;
 PyObject **entries=NULL,**moves=NULL,**inserts=NULL,**pops=NULL;unsigned long long *hits=NULL,*misses=NULL;Py_ssize_t count=0;unsigned long long logical=0,expert=0,nhit=0,nmiss=0,ndirty=0;
 if(!caches||!stats||!near||!seq)goto error;count=PySequence_Size(caches);if(count<=0)goto error;
 entries=PyMem_Calloc(count,sizeof(PyObject*));moves=PyMem_Calloc(count,sizeof(PyObject*));inserts=PyMem_Calloc(count,sizeof(PyObject*));pops=PyMem_Calloc(count,sizeof(PyObject*));hits=PyMem_Calloc(count,sizeof(unsigned long long));misses=PyMem_Calloc(count,sizeof(unsigned long long));
 if(!entries||!moves||!inserts||!pops||!hits||!misses){PyErr_NoMemory();goto error;}
 for(Py_ssize_t i=0;i<count;i++){
  PyObject *cache=PyList_GetItem(caches,i),*callback=GET(cache,CALLBACK);if(!callback)goto error;
  if(callback!=Py_None){Py_DECREF(callback);PyErr_SetString(PyExc_ValueError,"indexed cache needs reference path");goto error;}Py_DECREF(callback);
  entries[i]=GET(cache,ENTRIES);moves[i]=entries[i]?PyObject_GetAttrString(entries[i],"move_to_end"):NULL;inserts[i]=PyObject_GetAttrString(cache,"insert");pops[i]=entries[i]?PyObject_GetAttrString(entries[i],"popitem"):NULL;if(!entries[i]||!moves[i]||!inserts[i]||!pops[i])goto error;
 }
 out=PyList_New(PySequence_Fast_GET_SIZE(seq));if(!out)goto error;
 for(Py_ssize_t u=0;u<PySequence_Fast_GET_SIZE(seq);u++){
  PyObject *unit=PySequence_Fast_GET_ITEM(seq,u),*tiles=PyTuple_GET_ITEM(unit,0),*tensor=PyTuple_GET_ITEM(unit,1),*reads=PyList_New(0),*writes=PyList_New(0),*classes=PyList_New(0),*phase=NULL;int isexpert=PyObject_RichCompareBool(tensor,expert_s,Py_EQ);
  if(!reads||!writes||!classes||isexpert<0)goto unit_error;
  for(Py_ssize_t t=0;t<PyTuple_GET_SIZE(tiles);t++){
   PyObject *tile=PyTuple_GET_ITEM(tiles,t),*stackobj=PyTuple_GET_ITEM(tile,0),*key=PyTuple_GET_ITEM(tile,1),*size=PyTuple_GET_ITEM(tile,2);Py_ssize_t stack=PyLong_AsSsize_t(stackobj);unsigned long long bytes=PyLong_AsUnsignedLongLong(size);
   if(PyErr_Occurred()||stack<0||stack>=count)goto unit_error;
   logical+=bytes;if(isexpert)expert+=bytes;
   PyObject *found=PyDict_GetItemWithError(entries[stack],key);
   if(found&&found!=Py_None){PyObject *ret=PyObject_CallOneArg(moves[stack],key);if(!ret)goto unit_error;Py_DECREF(ret);hits[stack]++;nhit++;continue;}
   if(PyErr_Occurred())goto unit_error;misses[stack]++;nmiss++;
   PyObject *evicted=insert_weight(PyList_GET_ITEM(caches,stack),entries[stack],pops[stack],inserts[stack],key,size,bytes),*ret=NULL;if(!evicted)goto unit_error;
   ret=PyObject_CallOneArg(near,stackobj);if(!ret){Py_DECREF(evicted);goto unit_error;}Py_DECREF(ret);
   for(Py_ssize_t j=0;j<PyTuple_GET_SIZE(evicted);j++){
    PyObject *entry=PyTuple_GET_ITEM(evicted,j),*dirty=GET(entry,DIRTY);if(!dirty){Py_DECREF(evicted);goto unit_error;}int yes=PyObject_IsTrue(dirty);Py_DECREF(dirty);if(yes<0){Py_DECREF(evicted);goto unit_error;}
    if(yes){PyObject *amount=GET(entry,BYTES),*key2=GET(entry,KEY),*cls=key2?PyObject_Str(PyTuple_GET_ITEM(key2,0)):NULL,*write=amount?PyTuple_Pack(3,stackobj,write_s,amount):NULL;Py_XDECREF(amount);Py_XDECREF(key2);if(!cls||!write||PyList_Append(writes,write)<0||PyList_Append(classes,cls)<0){Py_XDECREF(cls);Py_XDECREF(write);Py_DECREF(evicted);goto unit_error;}Py_DECREF(cls);Py_DECREF(write);ndirty++;}
   }
   Py_DECREF(evicted);ret=PyTuple_Pack(3,stackobj,read_s,size);if(!ret||PyList_Append(reads,ret)<0){Py_XDECREF(ret);goto unit_error;}Py_DECREF(ret);
  }
  phase=PyTuple_Pack(3,reads,writes,classes);if(!phase)goto unit_error;PyList_SET_ITEM(out,u,phase);Py_DECREF(reads);Py_DECREF(writes);Py_DECREF(classes);continue;
 unit_error:Py_XDECREF(reads);Py_XDECREF(writes);Py_XDECREF(classes);goto error;
 }
 for(Py_ssize_t i=0;i<count;i++)if(attr_count(PyList_GET_ITEM(caches,i),HITS,hits[i])<0||attr_count(PyList_GET_ITEM(caches,i),MISSES,misses[i])<0)goto error;
 if(add_count(stats,LWEIGHT,logical)<0||add_count(stats,LEXPERT,expert)<0||add_count(stats,CHITS,nhit)<0||add_count(stats,CMISSES,nmiss)<0||add_count(stats,DWRITE,ndirty)<0)goto error;
 goto finish;
 error:Py_CLEAR(out);
 finish:if(entries)for(Py_ssize_t i=0;i<count;i++)Py_XDECREF(entries[i]);if(moves)for(Py_ssize_t i=0;i<count;i++)Py_XDECREF(moves[i]);if(inserts)for(Py_ssize_t i=0;i<count;i++)Py_XDECREF(inserts[i]);if(pops)for(Py_ssize_t i=0;i<count;i++)Py_XDECREF(pops[i]);PyMem_Free(pops);PyMem_Free(entries);PyMem_Free(moves);PyMem_Free(inserts);PyMem_Free(hits);PyMem_Free(misses);Py_XDECREF(caches);Py_XDECREF(stats);Py_XDECREF(near);Py_XDECREF(seq);return out;
}

static PyObject *kv_reads(PyObject *self,PyObject *args){
 PyObject *m,*reqid;int layer,stack,kt;long long first;double cursor,budget,bpt,totalio;
 if(!PyArg_ParseTuple(args,"OOiiLidddd",&m,&reqid,&layer,&stack,&first,&kt,&bpt,&cursor,&budget,&totalio))return NULL;
 if(first<=0||kt<=0||bpt<=0||totalio<=0)Py_RETURN_NONE;
 Py_ssize_t n=(first+kt-1)/kt;PyObject *caches=GET(m,CACHES),*valid=GET(m,VALID),*stats=GET(m,STATS),*keymap=GET(m,KEYS),*entries=NULL,*keys=PyList_New(n),*move=NULL,*consume=NULL,*keyset=NULL,*cache=NULL,*result=NULL;
 if(!caches||!valid||!stats||!keymap||!keys)goto error;
 cache=PyList_GetItem(caches,stack);if(!cache)goto error;entries=GET(cache,ENTRIES);if(!entries)goto error;
 for(Py_ssize_t i=0;i<n;i++){
  PyObject *key=Py_BuildValue("(OOin)",kv_s,reqid,layer,i);if(!key)goto error;PyList_SET_ITEM(keys,i,key);PyObject *v=PyDict_GetItemWithError(valid,key),*entry=PyDict_GetItemWithError(entries,key);long long expected=first-i*kt;if(expected>kt)expected=kt;
  if(!v||!entry||entry==Py_None||PyLong_AsLongLong(v)!=expected){if(PyErr_Occurred())goto error;Py_INCREF(Py_None);result=Py_None;goto done;}
 }
 move=PyObject_GetAttrString(entries,"move_to_end");consume=PyObject_GetAttrString(m,"_consume_phase");keyset=PyObject_GetItem(keymap,reqid);if(!move||!consume||!keyset)goto error;
 double charged=0.;unsigned long long consumed=0;
 for(Py_ssize_t i=0;i<n;i++){
  PyObject *key=PyList_GET_ITEM(keys,i),*ret=PyObject_CallOneArg(move,key);if(!ret)goto error;Py_DECREF(ret);PyObject *pair=Py_BuildValue("(iO)",stack,key);if(!pair||PySet_Add(keyset,pair)<0){Py_XDECREF(pair);goto error;}Py_DECREF(pair);
  long long tokens=first-i*kt;if(tokens>kt)tokens=kt;unsigned long long amount=(unsigned long long)(tokens*bpt);double part=budget*(double)amount/totalio;
  PyObject *pos=Py_BuildValue("(ddO)",cursor,part,kv_s),*kw=Py_BuildValue("{sK}","read_bytes",amount);if(!pos||!kw){Py_XDECREF(pos);Py_XDECREF(kw);goto error;}ret=PyObject_Call(consume,pos,kw);Py_DECREF(pos);Py_DECREF(kw);if(!ret)goto error;cursor=PyFloat_AsDouble(ret);Py_DECREF(ret);if(PyErr_Occurred())goto error;consumed+=amount;charged+=part;
 }
 if(attr_count(cache,HITS,(unsigned long long)n)<0||add_count(stats,CHITS,(unsigned long long)n)<0)goto error;
 result=Py_BuildValue("(dKd)",cursor,consumed,charged);goto done;
 error:Py_CLEAR(result);
 done:Py_XDECREF(caches);Py_XDECREF(valid);Py_XDECREF(stats);Py_XDECREF(keymap);Py_XDECREF(entries);Py_XDECREF(keys);Py_XDECREF(move);Py_XDECREF(consume);Py_XDECREF(keyset);return result;
}

static int merge_primitive(PyObject *m,PyObject *resource,PyObject *tensor,PyObject *direction,PyObject *logical,PyObject *physical,double wait,double busy){
 PyObject *rows=GET(m,ROWS),*seen=GET(m,SEEN),*kinds=GET(m,KINDCACHE),*kind=NULL,*key=NULL,*row=NULL,*set=NULL,*value=NULL,*fn=NULL;int ret=-1;
 if(!rows||!seen||!kinds)goto done;
 kind=PyDict_GetItemWithError(kinds,resource);Py_XINCREF(kind);
 if(!kind){if(PyErr_Occurred())goto done;fn=PyObject_GetAttrString(m,"_resource_kind");if(!fn)goto done;kind=PyObject_CallOneArg(fn,resource);Py_CLEAR(fn);if(!kind||PyDict_SetItem(kinds,resource,kind)<0)goto done;}
 key=PyTuple_Pack(2,kind,tensor);if(!key)goto done;row=PyDict_GetItemWithError(rows,key);Py_XINCREF(row);
 if(!row){if(PyErr_Occurred())goto done;fn=PyObject_GetAttrString(m,"_new_resource_row");if(!fn)goto done;row=PyObject_CallFunctionObjArgs(fn,kind,tensor,NULL);Py_CLEAR(fn);set=PySet_New(NULL);if(!row||!set||PyDict_SetItem(rows,key,row)<0||PyDict_SetItem(seen,key,set)<0)goto done;}
 else {set=PyDict_GetItemWithError(seen,key);Py_XINCREF(set);if(!set)goto done;}
 int found=PySet_Contains(set,resource);if(found<0)goto done;
 if(!found){PyObject *ids=PyDict_GetItemWithError(row,nm[RIDS]);if(!ids||PySet_Add(set,resource)<0||PyList_Append(ids,resource)<0)goto done;}
 int isread=PyObject_RichCompareBool(direction,read_s,Py_EQ);if(isread<0)goto done;
 if(add_value(row,isread?LREAD:LWRITE,logical)<0||add_value(row,isread?PREAD:PWRITE,physical)<0)goto done;
 value=PyFloat_FromDouble(wait);if(!value||add_value(row,WAIT,value)<0)goto done;Py_CLEAR(value);
 value=PyFloat_FromDouble(busy);if(!value||add_value(row,SERVICE,value)<0)goto done;ret=0;
 done:Py_XDECREF(rows);Py_XDECREF(seen);Py_XDECREF(kinds);Py_XDECREF(kind);Py_XDECREF(key);Py_XDECREF(row);Py_XDECREF(set);Py_XDECREF(value);Py_XDECREF(fn);return ret;
}

static PyObject *consume_primary(PyObject *self,PyObject *args){
 PyObject *m,*tensor;double cursor,budget;unsigned long long readbytes,writebytes;
 if(!PyArg_ParseTuple(args,"OddOKK",&m,&cursor,&budget,&tensor,&readbytes,&writebytes))return NULL;
 if(!readbytes&&!writebytes)return PyFloat_FromDouble(cursor+budget);
 PyObject *fabric=PyObject_GetAttrString(m,"fabric"),*lazy=NULL,*horizon=NULL,*effects=NULL,*key=NULL,*effect=NULL,*ssd=NULL,*af=NULL,*ai=NULL,*df=NULL,*di=NULL,*reservations=NULL,*journal=NULL,*value=NULL,*ret=NULL,*move=NULL;
 Py_buffer baf={0},bai={0},bdf={0},bdi={0};int buffer_count=0;
 if(!fabric)goto done;
 lazy=PyObject_GetAttrString(fabric,"lazy");horizon=PyObject_GetAttrString(fabric,"_horizon");if(!lazy||!horizon)goto done;
 double old_horizon=PyFloat_AsDouble(horizon);if(PyErr_Occurred())goto done;
 if(!PyObject_IsTrue(lazy)||cursor+1e-15<old_horizon){Py_INCREF(Py_None);ret=Py_None;goto done;}
 effects=PyObject_GetAttrString(fabric,"_effects");key=Py_BuildValue("(sKK)","primary",readbytes,writebytes);if(!effects||!key)goto done;
 effect=PyDict_GetItemWithError(effects,key);Py_XINCREF(effect);
 if(!effect){if(!PyErr_Occurred()){Py_INCREF(Py_None);ret=Py_None;}goto done;}
 ssd=PyObject_GetAttrString(effect,"ssd");if(!ssd)goto done;if(PyTuple_GET_SIZE(ssd)){Py_INCREF(Py_None);ret=Py_None;goto done;}
 af=PyObject_GetAttrString(fabric,"_acc_f");ai=PyObject_GetAttrString(fabric,"_acc_i");df=PyObject_GetAttrString(effect,"float_delta");di=PyObject_GetAttrString(effect,"int_delta");reservations=PyObject_GetAttrString(effect,"reservations");journal=PyObject_GetAttrString(fabric,"_journal");if(!af||!ai||!df||!di||!reservations||!journal)goto done;
 if(PyObject_GetBuffer(af,&baf,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT|PyBUF_WRITABLE)<0)goto done;buffer_count=1;
 if(PyObject_GetBuffer(ai,&bai,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT|PyBUF_WRITABLE)<0)goto done;buffer_count=2;
 if(PyObject_GetBuffer(df,&bdf,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0)goto done;buffer_count=3;
 if(PyObject_GetBuffer(di,&bdi,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0)goto done;buffer_count=4;
 if(baf.itemsize!=8||bai.itemsize!=8||baf.len!=bdf.len||bai.len!=bdi.len||strcmp(baf.format,"d")||strcmp(bdf.format,"d")){PyErr_SetString(PyExc_TypeError,"unexpected native counter arrays");goto done;}
 move=PyObject_GetAttrString(effects,"move_to_end");if(!move)goto done;value=PyObject_CallOneArg(move,key);if(!value)goto done;Py_CLEAR(value);
 double *fa=(double*)baf.buf,*fd=(double*)bdf.buf;uint64_t *ia=(uint64_t*)bai.buf,*id=(uint64_t*)bdi.buf;
 for(Py_ssize_t i=0;i<baf.len/8;i++)fa[i]+=fd[i];
 for(Py_ssize_t i=0;i<bai.len/8;i++)ia[i]+=id[i];
 value=PyObject_GetAttrString(effect,"horizon");if(!value)goto done;double end=cursor+PyFloat_AsDouble(value);Py_CLEAR(value);if(PyErr_Occurred())goto done;
 if(end>old_horizon){value=PyFloat_FromDouble(end);if(!value||PyObject_SetAttrString(fabric,"_horizon",value)<0)goto done;Py_CLEAR(value);}
 if(PyObject_SetAttrString(fabric,"_lazy_dirty",Py_True)<0)goto done;
 double last=cursor+budget;
 for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(reservations);i++){
  PyObject *v=PyTuple_GET_ITEM(reservations,i);double start=cursor+PyFloat_AsDouble(PyTuple_GET_ITEM(v,1)),finish=cursor+PyFloat_AsDouble(PyTuple_GET_ITEM(v,2));if(PyErr_Occurred())goto done;
  if(merge_primitive(m,PyTuple_GET_ITEM(v,0),tensor,PyTuple_GET_ITEM(v,5),PyTuple_GET_ITEM(v,3),PyTuple_GET_ITEM(v,4),start-cursor,finish-start)<0)goto done;
  if(finish>last)last=finish;
 }
 if(journal!=Py_None){value=Py_BuildValue("(Od)",effect,cursor);if(!value||PyList_Append(journal,value)<0)goto done;Py_CLEAR(value);}
 ret=PyFloat_FromDouble(last);
 done:if(buffer_count>=4)PyBuffer_Release(&bdi);if(buffer_count>=3)PyBuffer_Release(&bdf);if(buffer_count>=2)PyBuffer_Release(&bai);if(buffer_count>=1)PyBuffer_Release(&baf);
 Py_XDECREF(fabric);Py_XDECREF(lazy);Py_XDECREF(horizon);Py_XDECREF(effects);Py_XDECREF(key);Py_XDECREF(effect);Py_XDECREF(ssd);Py_XDECREF(af);Py_XDECREF(ai);Py_XDECREF(df);Py_XDECREF(di);Py_XDECREF(reservations);Py_XDECREF(journal);Py_XDECREF(value);Py_XDECREF(move);return ret;
}


static inline uint64_t mix64(uint64_t x){x+=UINT64_C(0x9E3779B97F4A7C15);x=(x^(x>>30))*UINT64_C(0xBF58476D1CE4E5B9);x=(x^(x>>27))*UINT64_C(0x94D049BB133111EB);return x^(x>>31);}
static PyObject *uniform_topk(PyObject *self,PyObject *args){
 PyObject *base,*output;unsigned long long experts;int topk;Py_buffer input={0},out={0};
 if(!PyArg_ParseTuple(args,"OKiO",&base,&experts,&topk,&output))return NULL;
 if(!experts||experts>INT64_MAX||topk<0||(unsigned long long)topk>experts){PyErr_SetString(PyExc_ValueError,"invalid expert/top-k geometry");return NULL;}
 if(PyObject_GetBuffer(base,&input,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0)return NULL;
 if(PyObject_GetBuffer(output,&out,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT|PyBUF_WRITABLE)<0){PyBuffer_Release(&input);return NULL;}
 if(input.itemsize!=8||out.itemsize!=8||out.len!=input.len*topk||(strcmp(input.format,"L")&&strcmp(input.format,"Q"))||(strcmp(out.format,"l")&&strcmp(out.format,"q"))){PyBuffer_Release(&out);PyBuffer_Release(&input);PyErr_SetString(PyExc_ValueError,"invalid routing buffer shape");return NULL;}
 uint64_t *b=(uint64_t*)input.buf;int64_t *p=(int64_t*)out.buf;int power2=(experts&(experts-1))==0;
 for(Py_ssize_t i=0;i<input.len/8;i++){
  for(int k=0;k<topk;k++){
   uint64_t attempt=0,v;int duplicate;
   do {v=mix64(b[i]^((uint64_t)k*UINT64_C(0x9E3779B97F4A7C15))^(attempt*UINT64_C(0xBF58476D1CE4E5B9)));v=power2?(v&(experts-1)):(v%experts);duplicate=0;for(int q=0;q<k;q++)if((uint64_t)p[i*topk+q]==v){duplicate=1;break;}attempt++;} while(duplicate);
   p[i*topk+k]=(int64_t)v;
  }
 }
 PyBuffer_Release(&out);PyBuffer_Release(&input);Py_RETURN_NONE;
}

static PyMethodDef methods[]={{"uniform_topk",uniform_topk,METH_VARARGS,"Bit-identical counter-based top-k without temporary per-choice arrays."},{"consume_primary",consume_primary,METH_VARARGS,"Cached exact primary service and counters without per-access Python objects."},{"record_reservations",record,METH_VARARGS,"Ordered exact counter updates."},{"expert_waves",expert_waves,METH_VARARGS,"Select immutable expert descriptors."},{"cache_phases",cache_phases,METH_VARARGS,"Bulk ordered cache phases; timing is processed by reference fabric."},{"resident_kv_reads",kv_reads,METH_VARARGS,"Resident-only read scan; miss returns None before mutation."},{NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_cpu_kernels",NULL,-1,methods};
PyMODINIT_FUNC PyInit__cpu_kernels(void){for(int i=0;i<NAMES;i++){nm[i]=PyUnicode_InternFromString(ns[i]);if(!nm[i])return NULL;}read_s=PyUnicode_InternFromString("read");write_s=PyUnicode_InternFromString("write");expert_s=PyUnicode_InternFromString("expert_weights");kv_s=PyUnicode_InternFromString("kv_cache");if(!read_s||!write_s||!expert_s||!kv_s)return NULL;return PyModule_Create(&module);}
