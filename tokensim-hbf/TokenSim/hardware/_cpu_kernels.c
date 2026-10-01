#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
/* The GIL is deliberately retained: each simulation is one process/thread. */
enum {ENTRIES,HITS,MISSES,STATS,ROWS,SEEN,KINDCACHE,RESOURCE,DIRECTION,LOGICAL,PHYSICAL,WAIT,BUSY,LREAD,LWRITE,PREAD,PWRITE,SERVICE,RIDS,CACHES,CALLBACK,DIRTY,KEY,BYTES,VALID,KEYS,LWEIGHT,LEXPERT,CHITS,CMISSES,DWRITE,CAPACITY,OCCUPANCY,PEAK,DIRTYEVICTIONS,NAMES};
static PyObject *nm[NAMES], *read_s, *write_s, *expert_s, *kv_s, *compressed_s;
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


/* Keep exact FIFO eviction order and replay the sparse index callback only
   for compressed_kv entries; all weight keys are callback no-ops. */
static int notify_sparse_index(PyObject *callback,PyObject *entry,int inserted){
 if(callback==Py_None)return 0;
 PyObject *key=GET(entry,KEY);if(!key)return -1;
 int tracked=PyTuple_Check(key)&&PyTuple_GET_SIZE(key)==4
     ?PyObject_RichCompareBool(PyTuple_GET_ITEM(key,0),compressed_s,Py_EQ):0;
 Py_DECREF(key);if(tracked<0)return -1;if(!tracked)return 0;
 PyObject *ret=PyObject_CallFunctionObjArgs(callback,entry,inserted?Py_True:Py_False,NULL);
 if(!ret)return -1;Py_DECREF(ret);return 0;
}
static PyObject *entry_type=NULL;
static PyObject *insert_weight(PyObject *cache,PyObject *entries,PyObject *pop,PyObject *fallback,PyObject *key,PyObject *size,unsigned long long bytes){
 PyObject *capobj=GET(cache,CAPACITY),*occobj=GET(cache,OCCUPANCY),*peakobj=GET(cache,PEAK),*callback=GET(cache,CALLBACK),*dirty=PyList_New(0),*entry=NULL,*ret=NULL,*value=NULL;unsigned long long cap,occ,peak,evictions=0;
 if(!capobj||!occobj||!peakobj||!callback||!dirty)goto done;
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
  if(notify_sparse_index(callback,victim,0)<0){Py_DECREF(pair);goto done;}
  Py_DECREF(pair);
 }
 if(!entry_type){PyObject *mod=PyImport_ImportModule("TokenSim.hardware.memory_fabric");if(!mod)goto done;entry_type=PyObject_GetAttrString(mod,"CacheEntry");Py_DECREF(mod);if(!entry_type)goto done;}
 entry=PyObject_CallFunctionObjArgs(entry_type,key,size,Py_False,NULL);if(!entry||PyObject_SetItem(entries,key,entry)<0)goto done;
 if(notify_sparse_index(callback,entry,1)<0)goto done;
 occ+=bytes;if(occ>peak)peak=occ;
 value=PyLong_FromUnsignedLongLong(occ);if(!value||PyObject_SetAttr(cache,nm[OCCUPANCY],value)<0)goto done;Py_CLEAR(value);
 value=PyLong_FromUnsignedLongLong(peak);if(!value||PyObject_SetAttr(cache,nm[PEAK],value)<0)goto done;
 if(evictions&&attr_count(cache,DIRTYEVICTIONS,evictions)<0)goto done;
 ret=PyList_AsTuple(dirty);
 done:Py_XDECREF(capobj);Py_XDECREF(occobj);Py_XDECREF(peakobj);Py_XDECREF(callback);Py_XDECREF(dirty);Py_XDECREF(entry);Py_XDECREF(value);return ret;
}

static PyObject *cache_phases(PyObject *self,PyObject *args){
 PyObject *m,*units;int count_weights=1;if(!PyArg_ParseTuple(args,"OO|p",&m,&units,&count_weights))return NULL;
 PyObject *caches=GET(m,CACHES),*stats=GET(m,STATS),*near=PyObject_GetAttrString(m,"_record_near_occupancy"),*seq=PySequence_Fast(units,"units must be sequence"),*out=NULL;
 PyObject **entries=NULL,**moves=NULL,**inserts=NULL,**pops=NULL;unsigned long long *hits=NULL,*misses=NULL;Py_ssize_t count=0;unsigned long long logical=0,expert=0,nhit=0,nmiss=0,ndirty=0;
 if(!caches||!stats||!near||!seq)goto error;count=PySequence_Size(caches);if(count<=0)goto error;
 entries=PyMem_Calloc(count,sizeof(PyObject*));moves=PyMem_Calloc(count,sizeof(PyObject*));inserts=PyMem_Calloc(count,sizeof(PyObject*));pops=PyMem_Calloc(count,sizeof(PyObject*));hits=PyMem_Calloc(count,sizeof(unsigned long long));misses=PyMem_Calloc(count,sizeof(unsigned long long));
 if(!entries||!moves||!inserts||!pops||!hits||!misses){PyErr_NoMemory();goto error;}
 for(Py_ssize_t i=0;i<count;i++){
  PyObject *cache=PyList_GetItem(caches,i);
  entries[i]=GET(cache,ENTRIES);moves[i]=entries[i]?PyObject_GetAttrString(entries[i],"move_to_end"):NULL;inserts[i]=PyObject_GetAttrString(cache,"insert");pops[i]=entries[i]?PyObject_GetAttrString(entries[i],"popitem"):NULL;if(!entries[i]||!moves[i]||!inserts[i]||!pops[i])goto error;
 }
 out=PyList_New(PySequence_Fast_GET_SIZE(seq));if(!out)goto error;
 for(Py_ssize_t u=0;u<PySequence_Fast_GET_SIZE(seq);u++){
  PyObject *unit=PySequence_Fast_GET_ITEM(seq,u),*tiles=PyTuple_GET_ITEM(unit,0),*tensor=PyTuple_GET_ITEM(unit,1),*reads=PyList_New(0),*writes=PyList_New(0),*classes=PyList_New(0),*phase=NULL;int isexpert=PyObject_RichCompareBool(tensor,expert_s,Py_EQ);
  if(!reads||!writes||!classes||isexpert<0)goto unit_error;
  for(Py_ssize_t t=0;t<PyTuple_GET_SIZE(tiles);t++){
   PyObject *tile=PyTuple_GET_ITEM(tiles,t),*stackobj=PyTuple_GET_ITEM(tile,0),*key=PyTuple_GET_ITEM(tile,1),*size=PyTuple_GET_ITEM(tile,2);Py_ssize_t stack=PyLong_AsSsize_t(stackobj);unsigned long long bytes=PyLong_AsUnsignedLongLong(size);
   if(PyErr_Occurred()||stack<0||stack>=count)goto unit_error;
   if(count_weights)logical+=bytes;if(count_weights&&isexpert)expert+=bytes;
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

static PyObject *engram_local_rows(PyObject *self,PyObject *args){
 PyObject *tokens_o,*ngrams_o,*buckets_o;int history,heads;
 unsigned long long seed,layer,rows,start_row,end_row;
 if(!PyArg_ParseTuple(args,"OiOiKKOKKK",&tokens_o,&history,&ngrams_o,&heads,
                     &seed,&layer,&buckets_o,&rows,&start_row,&end_row))return NULL;
 if(history<0||heads<1||!rows||start_row>end_row||end_row>rows){
  PyErr_SetString(PyExc_ValueError,"invalid Engram geometry");return NULL;
 }
 PyObject *tokens=PySequence_Fast(tokens_o,"token ids must be sequence"),
          *ngrams=PySequence_Fast(ngrams_o,"ngram sizes must be sequence"),
          *buckets=NULL,*out=NULL,*ret=NULL;
 if(!tokens||!ngrams)goto done;
 Py_ssize_t nt=PySequence_Fast_GET_SIZE(tokens),nn=PySequence_Fast_GET_SIZE(ngrams);
 if(history>nt||nn<1){PyErr_SetString(PyExc_ValueError,"invalid Engram token/history shape");goto done;}
 if(buckets_o!=Py_None){
  buckets=PySequence_Fast(buckets_o,"buckets must be sequence");
  if(!buckets||PySequence_Fast_GET_SIZE(buckets)!=nn*heads){PyErr_SetString(PyExc_ValueError,"invalid Engram buckets");goto done;}
 }
 out=PyList_New(0);if(!out)goto done;
 unsigned long long total=0;
 for(Py_ssize_t pos=history;pos<nt;pos++){
  Py_ssize_t selected_index=0;
  for(Py_ssize_t ni=0;ni<nn;ni++){
   long n=PyLong_AsLong(PySequence_Fast_GET_ITEM(ngrams,ni));
   if(PyErr_Occurred()||n<1||n>pos+1){PyErr_SetString(PyExc_ValueError,"invalid ngram size");goto done;}
   Py_ssize_t begin=pos-n+1;
   for(int head=0;head<heads;head++,selected_index++){
    uint64_t v=mix64((uint64_t)seed ^ ((uint64_t)layer*UINT64_C(0xD1B54A32D192ED03))
                    ^ ((uint64_t)n*UINT64_C(0xABC98388FB8FAC03))
                    ^ ((uint64_t)head*UINT64_C(0x8CB92BA72F3D8DD7)));
    for(Py_ssize_t ti=begin;ti<=pos;ti++){
     unsigned long long token=PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(tokens,ti));
     if(PyErr_Occurred())goto done;
     v=mix64(v^(uint64_t)token);
    }
    unsigned long long row;
    if(buckets){
     PyObject *pair=PySequence_Fast_GET_ITEM(buckets,selected_index);
     if(!PyTuple_Check(pair)||PyTuple_GET_SIZE(pair)!=2){PyErr_SetString(PyExc_ValueError,"bad Engram bucket");goto done;}
     unsigned long long off=PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair,0));
     unsigned long long mod=PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair,1));
     if(PyErr_Occurred()||!mod){PyErr_SetString(PyExc_ValueError,"bad Engram bucket modulus");goto done;}
     row=off+(v%mod);
    }else row=v%rows;
    total++;
    if(row>=start_row&&row<end_row){
     PyObject *x=PyLong_FromUnsignedLongLong(row-start_row);
     if(!x||PyList_Append(out,x)<0){Py_XDECREF(x);goto done;}Py_DECREF(x);
    }
   }
  }
 }
 ret=Py_BuildValue("(OK)",out,total);
 done:
 Py_XDECREF(tokens);Py_XDECREF(ngrams);Py_XDECREF(buckets);Py_XDECREF(out);return ret;
}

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


/* One compiled service packet replaces all Transfer/Reservation wrappers for
 * an already evaluated idle-start wave. Cache/eviction logic stays outside. */
static PyObject *replay_service_packet(PyObject *self, PyObject *args) {
 PyObject *m,*packet;double ready;long long count=1;int deferred=0;
 if(!PyArg_ParseTuple(args,"OOd|Lp",&m,&packet,&ready,&count,&deferred))return NULL;
 if(count<1){PyErr_SetString(PyExc_ValueError,"packet repetitions must be positive");return NULL;}
 PyObject *effect=PyTuple_GET_ITEM(packet,0),*recipes=PyTuple_GET_ITEM(packet,1),*deltas=PyTuple_GET_ITEM(packet,2);
 PyObject *f=PyObject_GetAttrString(m,"fabric"),*af=NULL,*ai=NULL,*df=NULL,*di=NULL,*rows=NULL,*seen=NULL,*stats=NULL,*journal=NULL,*ssd=NULL,*lazyssd=NULL,*rowfn=NULL,*v=NULL,*ret=NULL;
 Py_buffer a={0},b={0},c={0},d={0};int buffers=0;
 if(!f)goto done;
 af=PyObject_GetAttrString(f,"_acc_f");ai=PyObject_GetAttrString(f,"_acc_i");df=PyObject_GetAttrString(effect,"float_delta");di=PyObject_GetAttrString(effect,"int_delta");
 rows=GET(m,ROWS);seen=GET(m,SEEN);stats=GET(m,STATS);journal=PyObject_GetAttrString(f,"_journal");ssd=PyObject_GetAttrString(effect,"ssd");lazyssd=PyObject_GetAttrString(f,"_lazy_ssd");rowfn=PyObject_GetAttrString(m,"_new_resource_row");
 if(!af||!ai||!df||!di||!rows||!seen||!stats||!journal||!ssd||!lazyssd||!rowfn)goto done;
 if(PyObject_GetBuffer(af,&a,PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)<0)goto done;buffers=1;
 if(PyObject_GetBuffer(ai,&b,PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)<0)goto done;buffers=2;
 if(PyObject_GetBuffer(df,&c,PyBUF_C_CONTIGUOUS)<0)goto done;buffers=3;
 if(PyObject_GetBuffer(di,&d,PyBUF_C_CONTIGUOUS)<0)goto done;buffers=4;
 if(a.itemsize!=8||b.itemsize!=8||a.len!=c.len||b.len!=d.len){PyErr_SetString(PyExc_TypeError,"invalid packet counter arrays");goto done;}
 for(Py_ssize_t i=0;i<a.len/8;i++)((double*)a.buf)[i]+=count*((double*)c.buf)[i];
 for(Py_ssize_t i=0;i<b.len/8;i++)((uint64_t*)b.buf)[i]+=(uint64_t)count*((uint64_t*)d.buf)[i];
 for(Py_ssize_t i=0;!deferred&&i<PyTuple_GET_SIZE(ssd);i++){
  PyObject *row=PyTuple_GET_ITEM(ssd,i);v=PyTuple_Pack(2,PyTuple_GET_ITEM(row,1),PyTuple_GET_ITEM(row,2));
  if(!v||PyDict_SetItem(lazyssd,PyTuple_GET_ITEM(row,0),v)<0)goto done;Py_CLEAR(v);
 }
 v=PyObject_GetAttrString(effect,"horizon");if(!v)goto done;double horizon=ready+PyFloat_AsDouble(v);Py_CLEAR(v);if(PyErr_Occurred())goto done;
 v=PyObject_GetAttrString(f,"_horizon");if(!v)goto done;double old_horizon=PyFloat_AsDouble(v);Py_CLEAR(v);if(PyErr_Occurred())goto done;
 if(horizon>old_horizon){v=PyFloat_FromDouble(horizon);if(!v||PyObject_SetAttrString(f,"_horizon",v)<0)goto done;Py_CLEAR(v);}
 if(PyObject_SetAttrString(f,"_lazy_dirty",Py_True)<0)goto done;
 if(!deferred){
 v=PyObject_GetAttrString(f,"static_queue0_calls");if(!v)goto done;long long calls=PyLong_AsLongLong(v);Py_CLEAR(v);if(PyErr_Occurred())goto done;
 v=PyLong_FromLongLong(calls+1);if(!v||PyObject_SetAttrString(f,"static_queue0_calls",v)<0)goto done;Py_CLEAR(v);
 if(journal!=Py_None){v=Py_BuildValue("(Od)",effect,ready);if(!v||PyList_Append(journal,v)<0)goto done;Py_CLEAR(v);}
 }
 const int fields[]={LREAD,LWRITE,PREAD,PWRITE,WAIT,SERVICE};
 for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(recipes);i++){
  PyObject *recipe=PyTuple_GET_ITEM(recipes,i),*key=PyTuple_GET_ITEM(recipe,0),*ids=PyTuple_GET_ITEM(recipe,1),*amounts=PyTuple_GET_ITEM(recipe,2);
  PyObject *row=PyDict_GetItemWithError(rows,key),*members=PyDict_GetItemWithError(seen,key);
  if(!row){
   v=PyObject_CallFunctionObjArgs(rowfn,PyTuple_GET_ITEM(key,0),PyTuple_GET_ITEM(key,1),NULL);
   if(!v||PyDict_SetItem(rows,key,v)<0)goto done;Py_CLEAR(v);row=PyDict_GetItemWithError(rows,key);
   v=PySet_New(NULL);if(!v||PyDict_SetItem(seen,key,v)<0)goto done;Py_CLEAR(v);members=PyDict_GetItemWithError(seen,key);
  }
  if(!row||!members)goto done;
  PyObject *outids=PyDict_GetItemWithError(row,nm[RIDS]);if(!outids)goto done;
  for(Py_ssize_t j=0;j<PyTuple_GET_SIZE(ids);j++){
   PyObject *id=PyTuple_GET_ITEM(ids,j);int has=PySet_Contains(members,id);if(has<0)goto done;
   if(!has&&(PySet_Add(members,id)<0||PyList_Append(outids,id)<0))goto done;
  }
  for(int j=0;j<6;j++){
   PyObject *amount=PyTuple_GET_ITEM(amounts,j),*n=PyLong_FromLongLong(count);if(!n)goto done;
   v=PyNumber_Multiply(amount,n);Py_DECREF(n);if(!v||add_value(row,fields[j],v)<0)goto done;Py_CLEAR(v);
  }
 }
 for(Py_ssize_t i=0;i<PyTuple_GET_SIZE(deltas);i++){
  PyObject *pair=PyTuple_GET_ITEM(deltas,i),*key=PyTuple_GET_ITEM(pair,0),*amount=PyTuple_GET_ITEM(pair,1),*old=PyDict_GetItemWithError(stats,key);
  if(!old)goto done;PyObject *n=PyLong_FromLongLong(count);if(!n)goto done;PyObject *scaled=PyNumber_Multiply(amount,n);Py_DECREF(n);if(!scaled)goto done;v=PyNumber_Add(old,scaled);Py_DECREF(scaled);if(!v||PyDict_SetItem(stats,key,v)<0)goto done;Py_CLEAR(v);
 }
 ret=PyFloat_FromDouble(ready+PyFloat_AsDouble(PyTuple_GET_ITEM(packet,3)));
 done:
 if(buffers>=4)PyBuffer_Release(&d);if(buffers>=3)PyBuffer_Release(&c);if(buffers>=2)PyBuffer_Release(&b);if(buffers>=1)PyBuffer_Release(&a);
 Py_XDECREF(f);Py_XDECREF(af);Py_XDECREF(ai);Py_XDECREF(df);Py_XDECREF(di);Py_XDECREF(rows);Py_XDECREF(seen);Py_XDECREF(stats);Py_XDECREF(journal);Py_XDECREF(ssd);Py_XDECREF(lazyssd);Py_XDECREF(rowfn);Py_XDECREF(v);return ret;
}


static PyObject *direct_primary(PyObject *self, PyObject *args){
 PyObject *m,*spec,*tensor;double ready,budget;unsigned long long rb,wb;
 if(!PyArg_ParseTuple(args,"OOddOKK",&m,&spec,&ready,&budget,&tensor,&rb,&wb))return NULL;
 if(!rb&&!wb)return PyFloat_FromDouble(ready+budget);
 PyObject *f=PyObject_GetAttrString(m,"fabric"),*journal=NULL,*h=NULL,*af=NULL,*ai=NULL,*rows=NULL,*key=NULL,*row=NULL,*seen=NULL,*set=NULL,*v=NULL,*ret=NULL;
 Py_buffer a={0},b={0};int buffers=0;
 if(!f)goto done;
 journal=PyObject_GetAttrString(f,"_journal");h=PyObject_GetAttrString(f,"_horizon");if(!journal||!h)goto done;
 if(journal!=Py_None||ready<PyFloat_AsDouble(h)){Py_INCREF(Py_None);ret=Py_None;goto done;}
 Py_ssize_t index=PyLong_AsSsize_t(PyTuple_GET_ITEM(spec,0));double bw=PyFloat_AsDouble(PyTuple_GET_ITEM(spec,1)),lat=PyFloat_AsDouble(PyTuple_GET_ITEM(spec,2));if(PyErr_Occurred())goto done;
 double rd=rb?rb/bw+lat:0.,wd=wb?wb/bw+lat:0.;double end=(ready+rd)+wd;
 af=PyObject_GetAttrString(f,"_acc_f");ai=PyObject_GetAttrString(f,"_acc_i");if(!af||!ai)goto done;
 if(PyObject_GetBuffer(af,&a,PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)<0)goto done;buffers=1;
 if(PyObject_GetBuffer(ai,&b,PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)<0)goto done;buffers=2;
 if(index<0||a.itemsize!=8||b.itemsize!=8||2*index+1>=a.len/8||3*index+2>=b.len/8||bw<=0||lat<0){PyErr_SetString(PyExc_ValueError,"invalid primary resource geometry");goto done;}
 ((double*)a.buf)[2*index]+=rd+wd;((double*)a.buf)[2*index+1]+=wb?rd:0.;
 ((uint64_t*)b.buf)[3*index]+=rb+wb;((uint64_t*)b.buf)[3*index+1]+=rb+wb;((uint64_t*)b.buf)[3*index+2]+=(rb>0)+(wb>0);
 v=PyFloat_FromDouble(end);if(!v||PyObject_SetAttrString(f,"_horizon",v)<0)goto done;Py_CLEAR(v);if(PyObject_SetAttrString(f,"_lazy_dirty",Py_True)<0)goto done;
 rows=GET(m,ROWS);seen=GET(m,SEEN);key=PyTuple_Pack(2,PyTuple_GET_ITEM(spec,4),tensor);if(!rows||!seen||!key)goto done;
 row=PyDict_GetItemWithError(rows,key);Py_XINCREF(row);set=PyDict_GetItemWithError(seen,key);Py_XINCREF(set);
 if(!row){
  PyObject *fn=PyObject_GetAttrString(m,"_new_resource_row");if(!fn)goto done;row=PyObject_CallFunctionObjArgs(fn,PyTuple_GET_ITEM(spec,4),tensor,NULL);Py_DECREF(fn);set=PySet_New(NULL);
  if(!row||!set||PyDict_SetItem(rows,key,row)<0||PyDict_SetItem(seen,key,set)<0)goto done;
 }
 if(!set)goto done;
 PyObject *resource=PyTuple_GET_ITEM(spec,3);int found=PySet_Contains(set,resource);if(found<0)goto done;
 if(!found){PyObject *ids=PyDict_GetItemWithError(row,nm[RIDS]);if(!ids||PySet_Add(set,resource)<0||PyList_Append(ids,resource)<0)goto done;}
 if(add_count(row,LREAD,rb)<0||add_count(row,PREAD,rb)<0||add_count(row,LWRITE,wb)<0||add_count(row,PWRITE,wb)<0)goto done;
 v=PyFloat_FromDouble(wb?rd:0.);if(!v||add_value(row,WAIT,v)<0)goto done;Py_CLEAR(v);v=PyFloat_FromDouble(rd+wd);if(!v||add_value(row,SERVICE,v)<0)goto done;Py_CLEAR(v);
 ret=PyFloat_FromDouble(end>ready+budget?end:ready+budget);
 done:if(buffers>=2)PyBuffer_Release(&b);if(buffers>=1)PyBuffer_Release(&a);Py_XDECREF(f);Py_XDECREF(journal);Py_XDECREF(h);Py_XDECREF(af);Py_XDECREF(ai);Py_XDECREF(rows);Py_XDECREF(key);Py_XDECREF(row);Py_XDECREF(seen);Py_XDECREF(set);Py_XDECREF(v);return ret;
}

/* Reuse refs/views only; all arithmetic/order is copied from consume_primary.
 * Opt-in campaign: fabric/resources/counter arrays are immutable in identity. */
static PyObject *consume_primary_fast(PyObject *self,PyObject *args){
 PyObject *m,*tensor;double cursor,budget;unsigned long long readbytes,writebytes;
 if(!PyArg_ParseTuple(args,"OddOKK",&m,&cursor,&budget,&tensor,&readbytes,&writebytes))return NULL;
 if(!readbytes&&!writebytes)return PyFloat_FromDouble(cursor+budget);
 PyObject *fabric=NULL,*refs=NULL,*effectrefs=NULL,*av=NULL,*iv=NULL,*dv=NULL,*ev=NULL,*erefkey=NULL,*eindex=NULL,*lazy=NULL,*horizon=NULL,*effects=NULL,*key=NULL,*effect=NULL,*ssd=NULL,*af=NULL,*ai=NULL,*df=NULL,*di=NULL,*reservations=NULL,*journal=NULL,*value=NULL,*ret=NULL,*move=NULL;
 Py_buffer baf={0},bai={0},bdf={0},bdi={0};int buffer_count=0;
 refs=PyObject_GetAttrString(m,"_cpu_primary_refs");
 if(!refs){if(PyErr_ExceptionMatches(PyExc_AttributeError))PyErr_Clear();else goto done;}
 if(refs){fabric=PyTuple_GET_ITEM(refs,0);Py_INCREF(fabric);}
 else fabric=PyObject_GetAttrString(m,"fabric");
 if(!fabric)goto done;
 lazy=PyObject_GetAttrString(fabric,"lazy");horizon=PyObject_GetAttrString(fabric,"_horizon");if(!lazy||!horizon)goto done;
 double old_horizon=PyFloat_AsDouble(horizon);if(PyErr_Occurred())goto done;
 if(!PyObject_IsTrue(lazy)||cursor+1e-15<old_horizon){Py_INCREF(Py_None);ret=Py_None;goto done;}
 if(refs){effects=PyTuple_GET_ITEM(refs,1);Py_INCREF(effects);}else effects=PyObject_GetAttrString(fabric,"_effects");key=Py_BuildValue("(sKK)","primary",readbytes,writebytes);if(!effects||!key)goto done;
 effect=PyDict_GetItemWithError(effects,key);Py_XINCREF(effect);
 if(!effect){if(!PyErr_Occurred()){Py_INCREF(Py_None);ret=Py_None;}goto done;}
 ssd=PyObject_GetAttrString(effect,"ssd");if(!ssd)goto done;if(PyTuple_GET_SIZE(ssd)){Py_INCREF(Py_None);ret=Py_None;goto done;}
 if(!refs){
  af=PyObject_GetAttrString(fabric,"_acc_f");ai=PyObject_GetAttrString(fabric,"_acc_i");move=PyObject_GetAttrString(effects,"move_to_end");
  if(!af||!ai||!move)goto done;
  av=PyMemoryView_FromObject(af);iv=PyMemoryView_FromObject(ai);if(!av||!iv)goto done;
  eindex=PyDict_New();if(!eindex)goto done;refs=PyTuple_Pack(6,fabric,effects,move,av,iv,eindex);if(!refs||PyObject_SetAttrString(m,"_cpu_primary_refs",refs)<0)goto done;Py_CLEAR(eindex);
 }else{move=PyTuple_GET_ITEM(refs,2);Py_INCREF(move);}
 eindex=PyTuple_GET_ITEM(refs,5);Py_INCREF(eindex);erefkey=PyLong_FromVoidPtr(effect);if(!erefkey)goto done;
 effectrefs=PyDict_GetItemWithError(eindex,erefkey);Py_XINCREF(effectrefs);if(!effectrefs&&PyErr_Occurred())goto done;
 if(!effectrefs||PyTuple_GET_ITEM(effectrefs,0)!=effect){
  Py_CLEAR(effectrefs);
  df=PyObject_GetAttrString(effect,"float_delta");di=PyObject_GetAttrString(effect,"int_delta");reservations=PyObject_GetAttrString(effect,"reservations");
  value=PyObject_GetAttrString(effect,"horizon");if(!df||!di||!reservations||!value)goto done;
  dv=PyMemoryView_FromObject(df);ev=PyMemoryView_FromObject(di);if(!dv||!ev)goto done;
  effectrefs=PyTuple_Pack(5,effect,dv,ev,reservations,value);Py_CLEAR(value);
  if(!effectrefs)goto done;if(PyDict_Size(eindex)>=256)PyDict_Clear(eindex);
  if(PyDict_SetItem(eindex,erefkey,effectrefs)<0)goto done;
 }else{reservations=PyTuple_GET_ITEM(effectrefs,3);Py_INCREF(reservations);}
 journal=PyObject_GetAttrString(fabric,"_journal");if(!journal)goto done;
 baf=*PyMemoryView_GET_BUFFER(PyTuple_GET_ITEM(refs,3));bai=*PyMemoryView_GET_BUFFER(PyTuple_GET_ITEM(refs,4));
 bdf=*PyMemoryView_GET_BUFFER(PyTuple_GET_ITEM(effectrefs,1));bdi=*PyMemoryView_GET_BUFFER(PyTuple_GET_ITEM(effectrefs,2));




 if(baf.itemsize!=8||bai.itemsize!=8||baf.len!=bdf.len||bai.len!=bdi.len||strcmp(baf.format,"d")||strcmp(bdf.format,"d")){PyErr_SetString(PyExc_TypeError,"unexpected native counter arrays");goto done;}
 if(!move)goto done;value=PyObject_CallOneArg(move,key);if(!value)goto done;Py_CLEAR(value);
 double *fa=(double*)baf.buf,*fd=(double*)bdf.buf;uint64_t *ia=(uint64_t*)bai.buf,*id=(uint64_t*)bdi.buf;
 for(Py_ssize_t i=0;i<baf.len/8;i++)fa[i]+=fd[i];
 for(Py_ssize_t i=0;i<bai.len/8;i++)ia[i]+=id[i];
 value=PyTuple_GET_ITEM(effectrefs,4);Py_INCREF(value);double end=cursor+PyFloat_AsDouble(value);Py_CLEAR(value);if(PyErr_Occurred())goto done;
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
 Py_XDECREF(erefkey);Py_XDECREF(eindex);Py_XDECREF(refs);Py_XDECREF(effectrefs);Py_XDECREF(av);Py_XDECREF(iv);Py_XDECREF(dv);Py_XDECREF(ev);Py_XDECREF(fabric);Py_XDECREF(lazy);Py_XDECREF(horizon);Py_XDECREF(effects);Py_XDECREF(key);Py_XDECREF(effect);Py_XDECREF(ssd);Py_XDECREF(af);Py_XDECREF(ai);Py_XDECREF(df);Py_XDECREF(di);Py_XDECREF(reservations);Py_XDECREF(journal);Py_XDECREF(value);Py_XDECREF(move);return ret;
}



static PyMethodDef methods[]={{"consume_primary_fast",consume_primary_fast,METH_VARARGS,"Exact primary arithmetic with bounded immutable reference reuse."},{"direct_primary",direct_primary,METH_VARARGS,"Exact idle one-bus read/write service, no shape memo needed."},{"replay_service_packet",replay_service_packet,METH_VARARGS,"Replay an exact idle transfer and its merged counters."},{"uniform_topk",uniform_topk,METH_VARARGS,"Bit-identical counter-based top-k without temporary per-choice arrays."},{"engram_local_rows",engram_local_rows,METH_VARARGS,"Bit-identical Engram n-gram rows filtered to one TP shard."},{"consume_primary",consume_primary,METH_VARARGS,"Cached exact primary service and counters without per-access Python objects."},{"record_reservations",record,METH_VARARGS,"Ordered exact counter updates."},{"expert_waves",expert_waves,METH_VARARGS,"Select immutable expert descriptors."},{"cache_phases",cache_phases,METH_VARARGS,"Bulk ordered cache phases; timing is processed by reference fabric."},{"resident_kv_reads",kv_reads,METH_VARARGS,"Resident-only read scan; miss returns None before mutation."},{NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_cpu_kernels",NULL,-1,methods};
PyMODINIT_FUNC PyInit__cpu_kernels(void){for(int i=0;i<NAMES;i++){nm[i]=PyUnicode_InternFromString(ns[i]);if(!nm[i])return NULL;}read_s=PyUnicode_InternFromString("read");write_s=PyUnicode_InternFromString("write");expert_s=PyUnicode_InternFromString("expert_weights");kv_s=PyUnicode_InternFromString("kv_cache");compressed_s=PyUnicode_InternFromString("compressed_kv");if(!read_s||!write_s||!expert_s||!kv_s||!compressed_s)return NULL;return PyModule_Create(&module);}
