import unittest
from types import SimpleNamespace
from search import Course, CourseSearch
from test_search import FixtureEncoder
from hybrid import HybridSearch
from course_rag import CourseAssistant, parse_intent, validate_answer

class RagTests(unittest.TestCase):
    def setUp(self):
        courses=[Course("Python","Python basics","https://www.coursera.org/learn/python","Beginner",4.5,"",provider="Coursera",access="free",duration="10 hours"),Course("Data","Data science","https://www.coursera.org/learn/data","Beginner",4.0,"",provider="Coursera",access="paid")]
        self.retrieval=HybridSearch(CourseSearch(courses,FixtureEncoder()))
    def test_filter(self):
        hits=self.retrieval.search("Python",access="free",max_hours=20)
        self.assertEqual([h.course.name for h in hits],["Python"])
    def test_bm25(self):
        self.assertEqual(self.retrieval.sparse("Python",{0,1}),[0])
    def test_followup(self):
        self.assertEqual(parse_intent("only free",{"level":"Beginner"}),{"level":"Beginner","access":"free"})
    def test_fallback(self):
        result,state=CourseAssistant(self.retrieval,SimpleNamespace(ready=False)).ask("free Python")
        self.assertEqual(len(result["records"]),1)
        self.assertFalse(result["items"])
    def test_citations(self):
        with self.assertRaises(ValueError):
            validate_answer({"items":[{"explanation":"test","course_ids":[99]}]},[{"id":1}])
    def test_generation(self):
        llm=SimpleNamespace(ready=True,complete=lambda *args:{"items":[{"explanation":"Start here","course_ids":[1]}]})
        result,_=CourseAssistant(self.retrieval,llm).ask("free Python")
        self.assertEqual(result["items"][0]["courses"][0]["title"],"Python")

if __name__=="__main__":
    unittest.main()
