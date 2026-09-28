import os,unittest
from pathlib import Path
from unittest.mock import patch
from research.hbf_campaign.static_p1.run import configure_cpu_acceleration

class CPUBinding(unittest.TestCase):
    def test_disabled_flags_do_not_inherit_shell(self):
        with patch.dict(os.environ,{'TOKENSIM_COMPILED_WAVES':'1','TOKENSIM_CPU_SERVICE_PACKETS':'1'}):
            configure_cpu_acceleration({'runtime':{},'model':{'id':'M1'}},Path('/unused'))
            self.assertEqual(os.environ['TOKENSIM_COMPILED_WAVES'],'0')
            self.assertEqual(os.environ['TOKENSIM_CPU_SERVICE_PACKETS'],'0')

    def case(self):
        return {'model':{'id':'M1'},'runtime':{'cpu_acceleration':{'enabled':True,'binary_file':'native.so','binary_sha256':'ok','source_sha256':'ok','wave_executor':{'enabled':True,'binary_file':'wave.so','binary_sha256':'ok','source_sha256':'ok'}}}}

    def test_both_binaries_and_sources_bound(self):
        with patch.dict(os.environ,{}),patch('research.hbf_campaign.static_p1.run.sha',return_value='ok') as digest:
            enabled,acceleration=configure_cpu_acceleration(self.case(),Path('/repo'))
            self.assertTrue(enabled);self.assertTrue(acceleration['enabled'])
            self.assertEqual(digest.call_count,4)
            self.assertEqual(os.environ['TOKENSIM_COMPILED_WAVES'],'1')

    def test_wrong_executor_hash_rejected(self):
        with patch.dict(os.environ,{}),patch('research.hbf_campaign.static_p1.run.sha',return_value='wrong'):
            with self.assertRaisesRegex(ValueError,'wave executor binary mismatch'):configure_cpu_acceleration(self.case(),Path('/repo'))

    def test_executor_requires_native_cache(self):
        case=self.case();case['runtime']['cpu_acceleration']['enabled']=False
        with patch.dict(os.environ,{}):
            with self.assertRaisesRegex(ValueError,'requires native'):configure_cpu_acceleration(case,Path('/repo'))
