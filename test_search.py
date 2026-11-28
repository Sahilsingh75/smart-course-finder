from pathlib import Path
import tempfile
import unittest

import numpy as np

from search import Course, CourseSearch, load_catalog, PROVIDER_ROUTES


class FixtureEncoder:
    def encode(self, texts, *, normalize_embeddings):
        assert normalize_embeddings
        return np.array(
            [[1, 0] if "python" in text.casefold() else [0.8, 0.6] for text in texts],
            dtype=np.float32,
        )


class SearchTests(unittest.TestCase):
    def test_rating_filter_applies_before_top_k(self):
        courses = [
            Course("Python", "", "https://courses.analyticsvidhya.com/courses/python", "Beginner", None, ""),
            Course("Data analysis", "", "https://courses.analyticsvidhya.com/courses/data", "Beginner", 4.8, ""),
        ]
        search = CourseSearch(courses, FixtureEncoder())
        default, _ = search.search("Python", limit=1)
        filtered, eligible = search.search("Python", min_rating=4.5, limit=1)
        self.assertEqual(default[0].course.name, "Python")
        self.assertEqual([match.course.name for match in filtered], ["Data analysis"])
        self.assertEqual(eligible, 1)
        self.assertEqual(search.search("Python", level="Advanced"), ([], 0))

    def test_catalogue_retains_paid_and_rejects_mismatched_links_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalogue.csv"
            path.write_text(
                "course_name,course_url,price,description,rating,provider,access_type\n"
                "Free one,https://courses.analyticsvidhya.com/courses/free,Free,Description,,Analytics Vidhya,free\n"
                "Duplicate,https://courses.analyticsvidhya.com/courses/free,Free,Other,4.5/5,Analytics Vidhya,free\n"
                "Paid,https://www.mygreatlearning.com/academy/premium/paid,Pro+ subscription,Description,4.5/5,Great Learning Academy,paid\n"
                "Unknown,https://www.coursera.org/learn/python,,Description,,Coursera,unknown\n"
                "Mismatch,https://www.coursera.org/learn/free,Free,Description,4.5/5,edX,free\n",
                encoding="utf-8",
            )
            courses = load_catalog(path)
        self.assertEqual([course.name for course in courses], ["Free one", "Paid", "Unknown"])
        self.assertIsNone(courses[0].rating)
        search = CourseSearch(courses, FixtureEncoder())
        matches, eligible = search.search("course", provider="Great Learning Academy", access="paid")
        self.assertEqual([match.course.name for match in matches], ["Paid"])
        self.assertEqual(eligible, 1)
        self.assertEqual(search.search("course", provider="Coursera", access="free"), ([], 0))

    def test_bundled_catalogue_uses_all_providers(self):
        courses = load_catalog(Path(__file__).resolve().parent / "course_catalogue.csv")
        self.assertEqual(len(courses), 4290)
        self.assertEqual({course.provider for course in courses}, set(PROVIDER_ROUTES))


if __name__ == "__main__":
    unittest.main()
