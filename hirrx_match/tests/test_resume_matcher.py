
import pytest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from hirrx_match.resume_matcher import DoctorResumeMatcher


class FakeModel:
    """Simple model substitute for testing without downloading AI models."""

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np
        return np.zeros((len(texts), 3))


@pytest.fixture
def matcher():

    instance = DoctorResumeMatcher.__new__(DoctorResumeMatcher)

    instance.model = FakeModel()

    instance.jobs = [
        {
            "job_id": "DOC_JOB_001",
            "job_title": "General Physician",
            "required_skills": [
                "MBBS",
                "Patient Care",
                "Diagnosis"
            ],
            "mandatory_qualifications": [
                "MBBS"
            ],
            "experience_required": 3
        },
        {
            "job_id": "DOC_JOB_002",
            "job_title": "Cardiologist",
            "required_skills": [
                "MBBS",
                "MD Cardiology",
                "ECG"
            ],
            "mandatory_qualifications": [
                "MBBS",
                "MD Cardiology"
            ],
            "experience_required": 5
        }
    ]

    return instance


def test_exact_skill_matching(matcher):

    score, matched = matcher.calculate_skill_score(
        ["MBBS", "Patient Care"],
        ["MBBS", "Patient Care"]
    )

    assert score == 100.0
    assert len(matched) == 2


def test_partial_skill_matching(matcher):

    score, matched = matcher.calculate_skill_score(
        ["MBBS", "ECG"],
        ["MBBS"]
    )

    assert score == 50.0
    assert matched == ["mbbs"]


def test_experience_score(matcher):

    score = matcher.calculate_experience_score(5, 5)

    assert score == 100.0


def test_lower_experience_score(matcher):

    score = matcher.calculate_experience_score(5, 2)

    assert score == 40.0


def test_missing_experience(matcher):

    score = matcher.calculate_experience_score(5, None)

    assert score is None


def test_mandatory_qualification_pass(matcher):

    resumes = [{
        "candidate_id": "CAND001",
        "candidate_name": "Dr. Rahul Sharma",
        "skills": ["MBBS", "Patient Care", "Diagnosis"],
        "experience_years": 5
    }]

    results = matcher.match_resumes(resumes)

    candidate = results[0]["candidates"][0]

    assert candidate["mandatory_qualification_status"] == "PASS"
    assert candidate["eligibility_status"] == "ELIGIBLE_FOR_REVIEW"


def test_missing_mandatory_qualification(matcher):

    resumes = [{
        "candidate_id": "CAND002",
        "candidate_name": "Dr. Rahul Sharma",
        "skills": ["MBBS", "Patient Care"],
        "experience_years": 5
    }]

    results = matcher.match_resumes(resumes)

    candidate = results[1]["candidates"][0]

    assert candidate["eligibility_status"] == "REVIEW_REQUIRED"
    assert "md cardiology" in candidate["missing_qualifications"]


def test_missing_experience_does_not_calculate_final_score(matcher):

    resumes = [{
        "candidate_id": "CAND003",
        "candidate_name": "Dr. Sample",
        "skills": ["MBBS", "Patient Care", "Diagnosis"],
        "experience_years": None
    }]

    results = matcher.match_resumes(resumes)

    candidate = results[0]["candidates"][0]

    assert candidate["experience_score"] is None
    assert candidate["match_percentage"] is None


def test_multiple_candidates_are_matched(matcher):

    resumes = [
        {
            "candidate_id": "CAND001",
            "candidate_name": "Dr. Rahul",
            "skills": ["MBBS", "Patient Care", "Diagnosis"],
            "experience_years": 5
        },
        {
            "candidate_id": "CAND002",
            "candidate_name": "Dr. Priya",
            "skills": ["MBBS", "MD Cardiology", "ECG"],
            "experience_years": 6
        }
    ]

    results = matcher.match_resumes(resumes)

    assert len(results) == 2
    assert len(results[0]["candidates"]) == 2
    assert len(results[1]["candidates"]) == 2


def test_empty_required_skills(matcher):

    score, matched = matcher.calculate_skill_score(
        [],
        ["MBBS"]
    )

    assert score == 0.0
    assert matched == []


def test_maternity_leave_does_not_reduce_matching_score(matcher):

    candidate_without_gap = {
        "candidate_id": "CAND010",
        "candidate_name": "Dr. Sample",
        "skills": ["MBBS", "Patient Care", "Diagnosis"],
        "experience_years": 5
    }

    candidate_with_maternity_gap = {
        "candidate_id": "CAND011",
        "candidate_name": "Dr. Sample",
        "skills": ["MBBS", "Patient Care", "Diagnosis"],
        "experience_years": 5,
        "employment_gaps": [
            {
                "duration_months": 12,
                "reason": "maternity_leave"
            }
        ]
    }

    result_without_gap = matcher.match_resumes(
        [candidate_without_gap]
    )

    result_with_gap = matcher.match_resumes(
        [candidate_with_maternity_gap]
    )

    score_without_gap = (
        result_without_gap[0]["candidates"][0]["match_percentage"]
    )

    score_with_gap = (
        result_with_gap[0]["candidates"][0]["match_percentage"]
    )

    assert score_without_gap == score_with_gap


def test_caregiving_gap_does_not_reduce_matching_score(matcher):

    candidate_without_gap = {
        "candidate_id": "CAND020",
        "candidate_name": "Dr. Sample",
        "skills": ["MBBS", "Patient Care", "Diagnosis"],
        "experience_years": 5
    }

    candidate_with_caregiving_gap = {
        "candidate_id": "CAND021",
        "candidate_name": "Dr. Sample",
        "skills": ["MBBS", "Patient Care", "Diagnosis"],
        "experience_years": 5,
        "employment_gaps": [
            {
                "duration_months": 8,
                "reason": "caregiving"
            }
        ]
    }

    result_without_gap = matcher.match_resumes(
        [candidate_without_gap]
    )

    result_with_gap = matcher.match_resumes(
        [candidate_with_caregiving_gap]
    )

    score_without_gap = (
        result_without_gap[0]["candidates"][0]["match_percentage"]
    )

    score_with_gap = (
        result_with_gap[0]["candidates"][0]["match_percentage"]
    )

    assert score_without_gap == score_with_gap
