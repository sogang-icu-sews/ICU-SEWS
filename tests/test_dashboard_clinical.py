from sews_batch.clinical import ClinicalRequest, score_window


def test_worst_observation_and_current_qsofa_include_clinical_context():
    request = ClinicalRequest.model_validate(
        {
            "patient_id": "patient",
            "prior_observations": [
                {"ICULOS": 2, "Platelets": 49, "Bilirubin_total": 1.2, "MAP": 70}
            ],
            "observations": [
                {"ICULOS": 24, "Platelets": 70, "Creatinine": 2, "MAP": 75},
                {"ICULOS": 25, "SBP": 100, "Creatinine": 1, "MAP": 72},
            ],
        }
    )
    report = score_window(request)
    assert report.total is None
    assert [c.score for c in report.qsofa] == [None, 1, None]
    assert [c.score for c in report.components] == [3, 1, 2, 0, None, None]
    assert [c.status for c in report.components] == [
        "확정",
        "확정",
        "부분",
        "부분",
        "계산 불가",
        "계산 불가",
    ]
    assert report.components[0].hour == 2
