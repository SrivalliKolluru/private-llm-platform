
import re
import json
from pathlib import Path

from pypdf import PdfReader
from docx import Document


class ResumeParser:

    # Medical skills used for initial keyword-based extraction
    MEDICAL_SKILLS = [
        "MBBS",
        "MD General Medicine",
        "MD Cardiology",
        "MD Pediatrics",
        "Patient Care",
        "Diagnosis",
        "Clinical Documentation",
        "Emergency Care",
        "ECG",
        "Echocardiography",
        "Cardiac Care",
        "Child Healthcare",
        "Vaccination",
        "Medical Records Management",
        "Surgery",
        "Internal Medicine",
        "ICU Management",
        "Critical Care",
        "Anesthesia",
        "Radiology",
        "Pathology",
        "Pharmacology",
        "Nursing",
        "First Aid",
        "Patient Assessment"
    ]

    def extract_text(self, file_path):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Resume not found: {file_path}"
            )

        if file_path.stat().st_size == 0:
            raise ValueError("Resume file is empty.")

        extension = file_path.suffix.lower()

        if extension == ".pdf":

            reader = PdfReader(str(file_path))

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif extension == ".docx":

            document = Document(str(file_path))

            text_parts = [
                paragraph.text
                for paragraph in document.paragraphs
            ]

            # Also read text from tables
            for table in document.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text_parts.append(cell.text)

            text = "\n".join(text_parts)

        else:
            raise ValueError(
                "Only PDF and DOCX files are supported."
            )

        if not text.strip():
            raise ValueError(
                "No readable text found. "
                "The PDF may be scanned and require OCR."
            )

        return text.strip()

    def extract_name(self, text):

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        for line in lines[:8]:

            if (
                "@" in line
                or re.search(r"\d", line)
                or len(line) > 60
            ):
                continue

            if re.search(
                r"resume|curriculum vitae|general physician|"
                r"cardiologist|pediatrician|email|phone",
                line,
                re.IGNORECASE
            ):
                continue

            name = re.sub(
                r"^(dr\.?|mr\.?|mrs\.?|ms\.?)\s*",
                "",
                line,
                flags=re.IGNORECASE
            )

            if re.fullmatch(
                r"[A-Za-z][A-Za-z .'-]{1,59}",
                name
            ):
                return line

        return None

    def extract_email(self, text):

        match = re.search(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            text
        )

        return match.group(0) if match else None

    def extract_phone(self, text):

        pattern = (
            r"(?<!\d)"
            r"(?:\+?91[\s-]?)?"
            r"[6-9]\d{4}[\s-]?\d{5}"
            r"(?!\d)"
        )

        match = re.search(pattern, text)

        if match:
            return re.sub(r"\s+", " ", match.group(0)).strip()

        return None

    def extract_experience(self, text):

        patterns = [
            r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+of\s+experience",
            r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*\+?\s*years?"
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                text,
                re.IGNORECASE
            )

            if match:
                return float(match.group(1))

        return None

    def extract_skills(self, text):

        found_skills = []
        normalized_text = text.lower()

        for skill in self.MEDICAL_SKILLS:

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(skill.lower())
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, normalized_text):
                found_skills.append(skill)

        return found_skills

    def parse_resume(self, file_path):

        text = self.extract_text(file_path)

        result = {
            "file_name": Path(file_path).name,
            "candidate_name": self.extract_name(text),
            "email": self.extract_email(text),
            "phone": self.extract_phone(text),
            "experience_years": self.extract_experience(text),
            "skills": self.extract_skills(text),
            "resume_text": text
        }

        return result

    def parse_multiple_resumes(self, folder_path):

        folder = Path(folder_path)

        if not folder.exists():
            raise FileNotFoundError(
                f"Resume folder not found: {folder}"
            )

        results = []

        files = sorted(
            list(folder.glob("*.pdf"))
            + list(folder.glob("*.docx"))
        )

        for file_path in files:

            try:
                result = self.parse_resume(file_path)
                result["status"] = "Success"

            except Exception as error:

                result = {
                    "file_name": file_path.name,
                    "status": "Failed",
                    "error": str(error)
                }

            results.append(result)

        return results


if __name__ == "__main__":

    parser = ResumeParser()

    resume_folder = Path("hirrx_match/resumes")

    print("\nHIRRX RESUME PARSER")
    print("=" * 55)

    results = parser.parse_multiple_resumes(resume_folder)

    if not results:
        print("No PDF or DOCX resumes found.")

    for result in results:

        print("\nRESUME DETAILS")
        print("-" * 55)

        print("File:", result["file_name"])
        print("Status:", result["status"])

        if result["status"] == "Success":

            print("Candidate Name:", result["candidate_name"])
            print("Email:", result["email"])
            print("Phone:", result["phone"])
            print("Experience:", result["experience_years"])

            print("Medical Skills:")

            for skill in result["skills"]:
                print(" -", skill)

            print("\nExtracted Text:")
            print(result["resume_text"])

        else:
            print("Error:", result["error"])

    # Save extraction results as JSON
    output_path = Path("hirrx_match/parsed_resumes.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 55)
    print("Total resumes processed:", len(results))
    print("Results saved to:", output_path)
    print("HIRRX RESUME PARSING COMPLETED")
