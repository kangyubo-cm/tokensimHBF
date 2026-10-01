import unittest,os,random
from unittest.mock import patch
from TokenSim.llm.llm_request import Request
class LogicalCompactTest(unittest.TestCase):
 def make(self,fast,prompt,block=16):
  with patch.dict(os.environ,{"TOKENSIM_COMPACT_LOGICAL_BLOCKS":"1"if fast else"0"}):
   return Request(1,prompt,200,block_size=block)
 def test_boundaries_and_all_block_fields(self):
  for size in [1,16,64]:
   for prompt in [0,1,15,16,17,127,128,129,32768]:
    old=self.make(False,prompt,size);new=self.make(True,prompt,size)
    for count in [0,1,1,size,3*size+1,19]:
     old._append_tokens(count);new._append_tokens(count)
     self.assertEqual(old.num_logical_token_blocks,new.num_logical_token_blocks)
    self.assertEqual([(b.block_id,b.block_size,b.num_tokens)for b in old._logical_token_blocks],
                     [(b.block_id,b.block_size,b.num_tokens)for b in new._logical_token_blocks])
    # Once materialized, public/private mutation uses the same real objects.
    old._append_tokens(7);new._append_tokens(7)
    self.assertEqual([(b.block_id,b.num_tokens)for b in old._logical_token_blocks],
                     [(b.block_id,b.num_tokens)for b in new._logical_token_blocks])
 def test_large_input_stays_compact_until_debug_access(self):
  req=self.make(True,10_000_003)
  self.assertIsNone(req._logical_blocks_list)
  self.assertEqual(req.num_logical_token_blocks,(10_000_003+15)//16)
  req._append_tokens(32)
  self.assertIsNone(req._logical_blocks_list)
  self.assertEqual(req.num_logical_token_blocks,(10_000_035+15)//16)
 def test_decoder_growth_and_physical_list_independent(self):
  old=self.make(False,15);new=self.make(True,15)
  for i in range(200):
   old._append_tokens(1);new._append_tokens(1)
   self.assertEqual(old.num_logical_token_blocks,new.num_logical_token_blocks)
  self.assertEqual(old._physical_token_blocks,new._physical_token_blocks)
if __name__=="__main__":unittest.main()
