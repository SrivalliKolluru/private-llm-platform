
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class DoctorResumeMatcher:

    def __init__(self, job_path):

        self.job_path = Path(job_path)

        with open(self.job_path, "r", encoding="utf-8") as file:
            self.jobs = json.load(file)

        print("Loading semantic matching model...")

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Model loaded successfully!")

    # Load successfully parsed resumes
    def load_resumes(self, resume_path):

        resume_path = Path(resume_path)

        if not resume_path.exists():
            raise FileNotFoundError(
                f"Parsed resume file not found: {resume_path}"
            )

        with open(resume_path, "r", encoding="utf-8") as file:
            parsed_resumes = json.load(file)

        resumes = []

        for index, resume in enumerate(parsed_resumes, 1):

            if resume.get("status") != "Success":
                continue

            experience = resume.get("experience_years")

            resumes.append({
                "candidate_id": f"CAND{index:03d}",
                "candidate_name": resume.get("candidate_name"),
                "email": resume.get("email"),
                "phone": resume.get("phone"),
                "skills": resume.get("skills", []),
                "experience_years": (
                    float(experience)
                    if experience is not None
                    else None
                )
            })

        return resumes

    # Calculate skill matching score
    def calculate_skill_score(
        self,
        required_skills,
        candidate_skills
    ):

        if not required_skills:
            return 0.0, []

        required = [
            skill.lower().strip()
            for skill in required_skills
        ]

        candidate = [
            skill.lower().strip()
            for skill in candidate_skills
        ]

        matched = [
            skill for skill in required
            if skill in candidate
        ]

        unmatched = [
            skill for skill in required
            if skill not in matched
        ]

        if unmatched and candidate:

            required_embeddings = self.model.encode(
                unmatched,
                normalize_embeddings=True
            )

            candidate_embeddings = self.model.encode(
                candidate,
                normalize_embeddings=True
            )

            similarities = np.dot(
                required_embeddings,
                candidate_embeddings.T
            )

            for i, skill in enumerate(unmatched):

                best_similarity = float(
                    np.max(similarities[i])
                )

                if best_similarity >= 0.80:
                    matched.append(skill)

        score = (
            len(matched) / len(required)
        ) * 100

        return round(score, 2), matched

    # Calculate experience score
    def calculate_experience_score(
        self,
        required_experience,
        candidate_experience
    ):

        if candidate_experience is None:
            return None

        if required_experience <= 0:
            return 100.0

        score = min(
            candidate_experience / required_experience,
            1.0
        ) * 100

        return round(score, 2)

    # Generate a two-line candidate explanation
    def generate_explanation(
        self,
        matched_skills,
        required_skills,
        candidate_experience,
        required_experience,
        missing_qualifications
    ):

        matched_count = len(matched_skills)
        required_count = len(required_skills)

        if candidate_experience is None:
            experience_text = (
                "Experience information is unavailable."
            )
        else:
            experience_text = (
                f"Experience: {candidate_experience} years "
                f"against {required_experience} required years."
            )

        if missing_qualifications:
            qualification_text = (
                "Mandatory qualification review needed: "
                + ", ".join(missing_qualifications)
                + "."
            )
        else:
            qualification_text = (
                "All listed mandatory qualifications are satisfied."
            )

        line_one = (
            f"Matched {matched_count} of {required_count} "
            f"required skills. {experience_text}"
        )

        line_two = qualification_text

        return line_one + "\n" + line_two

    # Match resumes against all jobs
    def match_resumes(self, resumes):

        all_results = []

        for job in self.jobs:

            job_results = []

            mandatory_qualifications = [
                item.lower().strip()
                for item in job.get(
                    "mandatory_qualifications", []
                )
            ]

            for resume in resumes:

                skill_score, matched_skills = (
                    self.calculate_skill_score(
                        job["required_skills"],
                        resume["skills"]
                    )
                )

                candidate_skills = {
                    skill.lower().strip()
                    for skill in resume["skills"]
                }

                # Check mandatory qualifications
                matched_qualifications = [
                    qualification
                    for qualification in mandatory_qualifications
                    if qualification in candidate_skills
                ]

                missing_qualifications = [
                    qualification
                    for qualification in mandatory_qualifications
                    if qualification not in candidate_skills
                ]

                qualification_check = (
                    "PASS"
                    if not missing_qualifications
                    else "REVIEW_REQUIRED"
                )

                # Determine eligibility status
                eligibility_status = (
                    "ELIGIBLE_FOR_REVIEW"
                    if not missing_qualifications
                    else "REVIEW_REQUIRED"
                )

                # Calculate experience score
                experience_score = (
                    self.calculate_experience_score(
                        job["experience_required"],
                        resume["experience_years"]
                    )
                )

                # Calculate final matching score
                if experience_score is None:
                    final_score = None
                else:
                    final_score = (
                        skill_score * 0.80
                        + experience_score * 0.20
                    )

                matched_lower = {
                    skill.lower().strip()
                    for skill in matched_skills
                }

                missing_skills = [
                    skill
                    for skill in job["required_skills"]
                    if skill.lower().strip() not in matched_lower
                ]

                # Generate candidate explanation
                explanation = self.generate_explanation(
                    matched_skills=matched_skills,
                    required_skills=job["required_skills"],
                    candidate_experience=resume["experience_years"],
                    required_experience=job["experience_required"],
                    missing_qualifications=missing_qualifications
                )

                # Store candidate matching results
                job_results.append({

                    "candidate_id": resume["candidate_id"],
                    "candidate_name": resume["candidate_name"],

                    "job_id": job["job_id"],
                    "job_title": job["job_title"],

                    "match_percentage": (
                        round(final_score, 2)
                        if final_score is not None
                        else None
                    ),

                    "skill_score": skill_score,
                    "experience_score": experience_score,

                    "matched_skills": matched_skills,
                    "missing_skills": missing_skills,

                    "mandatory_qualification_status":
                        qualification_check,

                    "eligibility_status":
                        eligibility_status,

                    "matched_qualifications":
                        matched_qualifications,

                    "missing_qualifications":
                        missing_qualifications,

                    "experience_years":
                        resume["experience_years"],

                    "required_experience":
                        job["experience_required"],

                    "explanation": explanation
                })

            # Rank candidates by matching score
            job_results.sort(
    key=lambda item: (
        item["eligibility_status"] == "ELIGIBLE_FOR_REVIEW",
        item["match_percentage"] is not None,
        item["match_percentage"]
        if item["match_percentage"] is not None
        else -1
    ),
    reverse=True
)

            all_results.append({

                "job_id": job["job_id"],
                "job_title": job["job_title"],
                "candidates": job_results

            })

        return all_results


# Main program
if __name__ == "__main__":

    matcher = DoctorResumeMatcher(
        "hirrx_match/job_requirements.json"
    )

    resumes = matcher.load_resumes(
        "hirrx_match/parsed_resumes.json"
    )

    if not resumes:
        print("No successfully parsed resumes found.")
        raise SystemExit(1)

    results = matcher.match_resumes(resumes)

    print("\nHIRRX AUTOMATED DOCTOR RESUME MATCHING")
    print("=" * 65)

    for job in results:

        print("\nJob:", job["job_title"])
        print("Job ID:", job["job_id"])
        print("-" * 65)

        for candidate in job["candidates"]:

            print("\nCandidate:", candidate["candidate_id"])
            print("Name:", candidate["candidate_name"])

            print(
                "Match:",
                str(candidate["match_percentage"]) + "%"
                if candidate["match_percentage"] is not None
                else "Not calculated"
            )

            print("Skill Score:", candidate["skill_score"])
            print("Experience Score:", candidate["experience_score"])

            print(
                "Qualification Status:",
                candidate["mandatory_qualification_status"]
            )

            print(
                "Eligibility Status:",
                candidate["eligibility_status"]
            )

            print(
                "Matched Qualifications:",
                candidate["matched_qualifications"]
            )

            print(
                "Missing Qualifications:",
                candidate["missing_qualifications"]
            )

            print("Matched Skills:", candidate["matched_skills"])
            print("Missing Skills:", candidate["missing_skills"])

            print("Explanation:")
            print(candidate["explanation"])

            print("-" * 45)

    # Save results to JSON
    output_path = Path(
        "hirrx_match/matching_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nMatching results saved to:", output_path)
    print("HIRRX MATCHING COMPLETED")
