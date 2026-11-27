
import json
from pathlib import Path

from hirrx_match.resume_matcher import DoctorResumeMatcher


BASE_DIR = Path(__file__).resolve().parents[2]
EVALUATION_DIR = Path(__file__).resolve().parent


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def calculate_fairness(results, resumes_data):

    # Group information is used only for reporting.
    # It is NOT passed into the matching or scoring engine.
    candidate_groups = {
        item["candidate_id"]: item.get("synthetic_group", "Unknown")
        for item in resumes_data
    }

    fairness_results = []

    overall = {
        "Group_A": {"applicants": 0, "selected": 0},
        "Group_B": {"applicants": 0, "selected": 0}
    }

    for group in overall:
        overall[group]["applicants"] = sum(
            1 for item in resumes_data
            if item.get("synthetic_group") == group
        )

    for job in results:

        candidates = job["candidates"]

        # Top 10 candidates for this job
        top_candidates = candidates[:10]

        selected_counts = {
            "Group_A": 0,
            "Group_B": 0
        }

        for candidate in top_candidates:

            group = candidate_groups.get(
                candidate["candidate_id"],
                "Unknown"
            )

            if group in selected_counts:
                selected_counts[group] += 1
                overall[group]["selected"] += 1

        group_report = {}

        for group in ["Group_A", "Group_B"]:

            applicant_count = overall[group]["applicants"]
            selected_count = selected_counts[group]

            selection_rate = (
                selected_count / applicant_count
                if applicant_count else 0
            )

            group_report[group] = {
                "applicants": applicant_count,
                "top_10_selected": selected_count,
                "selection_rate": round(selection_rate, 4)
            }

        rate_a = group_report["Group_A"]["selection_rate"]
        rate_b = group_report["Group_B"]["selection_rate"]

        if max(rate_a, rate_b) == 0:
            selection_rate_ratio = None
        else:
            selection_rate_ratio = (
                min(rate_a, rate_b) / max(rate_a, rate_b)
            )

        if selection_rate_ratio is None:
            status = "INSUFFICIENT_SELECTION_DATA"
        elif selection_rate_ratio < 0.80:
            status = "INVESTIGATION_REQUIRED"
        else:
            status = "NO_THRESHOLD_ALERT"

        fairness_results.append({

            "job_id": job["job_id"],
            "job_title": job["job_title"],
            "top_n": 10,

            "group_selection": group_report,

            "selection_rate_ratio": (
                round(selection_rate_ratio, 4)
                if selection_rate_ratio is not None
                else None
            ),

            "status": status
        })

    # Overall selection rate across all five jobs
    overall_report = {}

    for group in ["Group_A", "Group_B"]:

        applicants = overall[group]["applicants"]
        selected = overall[group]["selected"]

        total_opportunities = applicants * len(results)

        rate = (
            selected / total_opportunities
            if total_opportunities else 0
        )

        overall_report[group] = {
            "applicants": applicants,
            "top_10_selections_across_jobs": selected,
            "selection_rate": round(rate, 4)
        }

    overall_rate_a = overall_report["Group_A"]["selection_rate"]
    overall_rate_b = overall_report["Group_B"]["selection_rate"]

    if max(overall_rate_a, overall_rate_b) == 0:
        overall_ratio = None
    else:
        overall_ratio = (
            min(overall_rate_a, overall_rate_b)
            / max(overall_rate_a, overall_rate_b)
        )

    return {
        "description": (
            "Exploratory fairness evaluation using synthetic groups. "
            "Group labels are excluded from candidate scoring."
        ),
        "jobs_evaluated": len(results),
        "selection_method": "Top 10 candidates per job",
        "investigation_threshold": 0.80,
        "per_job_results": fairness_results,
        "overall_results": {
            "group_selection": overall_report,
            "selection_rate_ratio": (
                round(overall_ratio, 4)
                if overall_ratio is not None
                else None
            )
        },
        "interpretation": (
            "A selection-rate ratio below 0.80 is an exploratory "
            "investigation flag, not proof of discrimination or "
            "a legal compliance determination."
        )
    }


def main():

    resumes_data = load_json(
        EVALUATION_DIR / "evaluation_resumes.json"
    )

    jobs_data = load_json(
        EVALUATION_DIR / "evaluation_jobs.json"
    )

    # Convert evaluation profiles into the format
    # expected by the existing matching engine.
    resumes = []

    for item in resumes_data:

        resumes.append({

            "candidate_id": item["candidate_id"],
            "candidate_name": item["candidate_name"],
            "email": None,
            "phone": None,

            "skills": list(dict.fromkeys(
                item.get("skills", []) + (
                    [item["qualification"]]
                    if item.get("qualification")
                    else []
                )
            )),

            "experience_years": item.get("experience_years")
        })

    # Run the existing matching engine.
    matcher = DoctorResumeMatcher(
        EVALUATION_DIR / "evaluation_jobs.json"
    )

    results = matcher.match_resumes(resumes)

    # Generate fairness report separately.
    fairness_report = calculate_fairness(
        results,
        resumes_data
    )

    output = {

        "total_candidates": len(resumes),
        "total_jobs": len(jobs_data),
        "total_comparisons": len(resumes) * len(jobs_data),

        "results": results,

        "fairness_report": fairness_report
    }

    # Save matching and fairness results.
    output_path = (
        EVALUATION_DIR / "evaluation_results.json"
    )

    fairness_path = (
        EVALUATION_DIR / "fairness_report.json"
    )

    save_json(output_path, output)
    save_json(fairness_path, fairness_report)

    # Print evaluation summary.
    print("\nHIRRX EVALUATION COMPLETED")
    print("=" * 55)

    print("Total candidates:", len(resumes))
    print("Total jobs:", len(jobs_data))
    print("Total comparisons:", len(resumes) * len(jobs_data))

    for job in results:

        candidates = job["candidates"]

        print("\nJob:", job["job_title"])
        print("Job ID:", job["job_id"])
        print("Candidates evaluated:", len(candidates))

        if candidates:

            print(
                "Top candidate:",
                candidates[0]["candidate_name"]
            )

            print(
                "Match percentage:",
                candidates[0]["match_percentage"]
            )

    # Print fairness summary.
    print("\nHIRRX FAIRNESS EVALUATION")
    print("=" * 55)

    for item in fairness_report["per_job_results"]:

        print("\nJob:", item["job_title"])

        for group, details in item["group_selection"].items():

            print(
                group,
                "| Selected:",
                details["top_10_selected"],
                "| Selection rate:",
                details["selection_rate"]
            )

        print(
            "Selection rate ratio:",
            item["selection_rate_ratio"]
        )

        print("Status:", item["status"])

    print("\nOverall fairness ratio:",
          fairness_report["overall_results"]["selection_rate_ratio"])

    print("\nMatching results saved to:", output_path)
    print("Fairness report saved to:", fairness_path)

    print("\nEvaluation runner finished successfully.")


if __name__ == "__main__":
    main()
