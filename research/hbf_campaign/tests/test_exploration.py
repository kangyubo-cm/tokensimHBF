import json,hashlib,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from research.hbf_campaign.queue import DispatchQueue
from research.hbf_campaign.exploration import validate_config

class ExplorationTests(unittest.TestCase):
    def test_exact_config_plan_and_large_scope_do_not_become_full_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);plan=p/"plan.jsonl";plan.write_text(json.dumps({"input_length":1024,"output_length":129,"timestamp":0})+"\n")
            cfg={"schema_version":"hbf-controlled-exploration-v1","experiment_scope":"controlled_conditions_only","non_scientific":False,"approval":{"status":"approved","reviewer":"manager"},"expected_requests":1,"code_commit":"c"*40,"source_configuration_sha256":"a"*64,"bound_assets":[],"plan_file":str(plan),"plan_sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),"controlled_shape":{"context_tokens":1024,"decode_tokens":128},"timeout_s":900}
            with patch("research.hbf_campaign.exploration.subprocess.check_output",side_effect=["c"*40,"", "c"*40,""]):
                validate_config(cfg,p)
                cfg["controlled_shape"]["decode_tokens"]=64
                with self.assertRaisesRegex(ValueError,"geometry"):validate_config(cfg,p)

    def test_one_queue_prioritizes_exploration_and_launches_separate_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);pilots=root/"pilot";pilots.mkdir();(pilots/"long.json").write_text(json.dumps({"non_scientific":True,"expected_requests":1,"plan_file":"unused","argv":[]}))
            q=DispatchQueue(mode="pilot",root=root,repo=Path.cwd(),pilot_config_dir=pilots,max_workers=1)
            try:
                old=next(iter(q.entries));q.mode="formal"
                with q.db:q.db.execute("UPDATE tasks_v2 SET mode='formal'")
                configs=root/"exploration/configs";configs.mkdir(parents=True);file=configs/"one.json"
                cfg={"case_id":"explore-one","code_commit":"c"*40,"model_id":"M4","timeout_s":900};file.write_text(json.dumps(cfg));sha=hashlib.sha256(file.read_bytes()).hexdigest()
                (root/"queue/exploration_batches.json").write_text(json.dumps({"schema_version":"hbf-exploration-registry-v1","cases":[{"repo":str(Path.cwd()),"config":str(file),"config_sha256":sha}]}))
                with patch("research.hbf_campaign.exploration.validate_config"):
                    self.assertTrue(q._load_exploration_registry());q._populate()
                key=next(k for k in q.entries if k!=old)
                self.assertEqual(q._dispatchable_pending(),[key])
                commands=[]
                def spawn(args,**kwargs):commands.append(args);return SimpleNamespace(pid=os.getpid())
                with patch("research.hbf_campaign.queue.subprocess.Popen",side_effect=spawn):q._start(key,4000000000)
                command=commands[0];self.assertEqual(command[command.index("--mode")+1],"exploration");self.assertIn("--pilot-config",command)
                row=q.db.execute("SELECT mode,output_dir FROM tasks_v2 WHERE run_key=?",(key,)).fetchone();self.assertEqual(row["mode"],"exploration");self.assertIn("/exploration/results/",row["output_dir"])
                self.assertEqual(q._dispatchable_pending(),[])
                with q.db:q.db.execute("UPDATE tasks_v2 SET state='succeeded' WHERE run_key=?",(key,))
                self.assertEqual(q._dispatchable_pending(),[old])
            finally:q.close()
