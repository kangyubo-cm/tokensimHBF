import unittest,tempfile
from TokenSim.hardware.host_template_catalog import HostTemplateCatalog,HostCatalogKeySet
import numpy as np
def template(index, planes=256):
    arrays = (np.arange(planes, dtype=np.int64),
              np.arange(planes, dtype=np.float64) + index / 1000.0,
              np.arange(planes, dtype=np.float64) * 1e-7)
    for array in arrays:
        array.flags.writeable = False
    return {"resources": {"bus": (index / 1000.0, 0.0, 1e-6, 0.0, 4096, 4096, 1)},
            "media": [(0, index % planes, *arrays, True, index / 1000.0)],
            "transfers": (("read", 4096, 4096, 1, 1e-5, ()),)}

def assert_template(test, actual, expected):
    test.assertEqual(actual["resources"], expected["resources"])
    test.assertEqual(actual["transfers"], expected["transfers"])
    test.assertEqual(len(actual["media"]), len(expected["media"]))
    for a, b in zip(actual["media"], expected["media"]):
        test.assertEqual(a[:2], b[:2])
        test.assertEqual(a[5:], b[5:])
        for x, y in zip(a[2:5], b[2:5]):
            test.assertEqual(x.dtype, y.dtype)
            test.assertEqual(x.shape, y.shape)
            test.assertEqual(x.tobytes(), y.tobytes())
            test.assertFalse(x.flags.writeable)

class CatalogTest(unittest.TestCase):
 def test_tuple_charge_and_historical_keys_survive_spill(self):
  with tempfile.TemporaryDirectory()as root:
   catalog=HostTemplateCatalog(max_entries=2,max_bytes=40000,root=root)
   keys=HostCatalogKeySet(root=root)
   for i in range(200):
    k=(1,("read",i,None));v=(template(i),123456+i)
    catalog[k]=v;keys.add(k)
   for i in range(200):
    k=(1.0,("read",i,None))
    self.assertIn(k,keys)
    value=catalog.get(k);self.assertEqual(value[1],123456+i)
    assert_template(self,value[0],template(i))
    keep=catalog.setdefault(k,(template(999),999))
    self.assertEqual(keep[1],123456+i)
   self.assertNotIn((1,("read",-1,None)),keys)
   self.assertLessEqual(catalog.resident_bytes,40000)
   self.assertLessEqual(keys.hot_bytes,4<<20)
   catalog.close();keys.close()
if __name__=="__main__":unittest.main()
