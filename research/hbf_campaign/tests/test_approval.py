import unittest

from research.hbf_campaign.run_case import approval_errors


class ApprovalTests(unittest.TestCase):
    def test_approval_binds_manifest_commit_and_exact_case_set(self):
        commit = "a" * 40
        file_sha = "b" * 64
        case = {"case_id": "c1", "code": {"commit": commit}}
        manifest = {"campaign_id": "hbf_arch_v1", "phase": "b200_prefix_off_v1",
                    "cases": [case, {"case_id": "c2"}]}
        approval = {"schema_version": "hbf-approval-v1", "status": "approved",
                    "campaign_id": "hbf_arch_v1", "phase": "b200_prefix_off_v1",
                    "configuration_schema_version": "hbf-campaign-v1",
                    "manifest_file_sha256": file_sha, "code_commit": commit,
                    "reviewer": "manager", "allowed_case_ids": ["c1"]}
        self.assertEqual(approval_errors(manifest, case, approval, file_sha), [])
        self.assertTrue(any("manifest_file_sha256" in e for e in
                            approval_errors(manifest, case, approval, "c" * 64)))
        approval["allowed_case_ids"] = ["c2"]
        self.assertTrue(any("case set" in e for e in
                            approval_errors(manifest, case, approval, file_sha)))


if __name__ == "__main__":
    unittest.main()
