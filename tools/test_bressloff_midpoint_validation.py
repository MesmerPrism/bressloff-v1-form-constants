import unittest
import bressloff_midpoint_validation as validation


class TestMidpointValidation(unittest.TestCase):
    def test_metadata_rejects_claim_permission(self):
        report = {"format": "bressloff-midpoint-even-path-v2", "model_family": "x",
                  "source_key": "x", "implementation_status": "x", "public_claim_level": "x",
                  "rights_status": "x", "parameters": {"n": 45, "m": 72},
                  "stability_claim_allowed": True}
        try:
            validation._metadata(report)
        except ValueError as exc:
            assert "permits" in str(exc)
        else:
            raise AssertionError("malformed claim metadata was accepted")


    def test_metadata_rejects_grid(self):
        report = {"format": "bressloff-midpoint-even-path-v2", "model_family": "x",
                  "source_key": "x", "implementation_status": "x", "public_claim_level": "x",
                  "rights_status": "x", "parameters": {"n": 4, "m": 3}}
        try:
            validation._metadata(report)
        except ValueError as exc:
            assert "grid" in str(exc)
        else:
            raise AssertionError("malformed grid metadata was accepted")


    def test_no_global_without_full_cover(self):
        result = validation.evaluate_interval([])
        assert result["status"] == "missing_interval"
        assert "global" not in result
