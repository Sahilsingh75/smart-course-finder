"""Separate advanced Gradio app; original app.py remains unchanged."""
from html import escape
from pathlib import Path
import gradio as gr
from search import CourseSearch, load_catalog
from hybrid import HybridSearch
from course_rag import CourseAssistant
from app import build_demo

def render(result):
    out=[f"<p>{escape(result['status'])}</p>"]
    for item in result["items"]:
        out.append("<p>"+escape(item["explanation"])+"</p><ul>")
        for c in item["courses"]:
            out.append(f'<li><a href="{escape(c["url"],quote=True)}" target="_blank" rel="noopener noreferrer">{escape(c["title"])}</a> — {escape(c["provider"])}</li>')
        out.append("</ul>")
    out.append("<h3>Retrieved catalogue evidence</h3><ul>")
    for c in result["records"]:
        out.append(f'<li><a href="{escape(c["url"],quote=True)}" target="_blank" rel="noopener noreferrer">{escape(c["title"])}</a> — {escape(c["access"])} | {escape(c["level"])} | {escape(c["duration"])}</li>')
    return "".join(out)+"</ul>"

def build_advanced(engine, reranker):
    assistant=CourseAssistant(HybridSearch(engine,reranker))
    def ask(query,state,transcript):
        try:
            result,state=assistant.ask(query,state)
            transcript=(transcript or [])[-5:]+[(query,render(result))]
            html="".join("<h3>"+escape(q)+"</h3>"+a for q,a in transcript)
            return html,state,transcript,""
        except ValueError as error:
            return "<p>"+escape(str(error))+"</p>",state,transcript,query
    with gr.Blocks(title="LearnPath AI",analytics_enabled=False) as demo:
        gr.Markdown("# LearnPath AI\nCourse discovery, comparisons and learning roadmaps grounded in the catalogue. AI answers require server configuration.")
        with gr.Tab("AI learning assistant"):
            state=gr.State({})
            transcript=gr.State([])
            query=gr.Textbox(label="Ask about courses",placeholder="Find free beginner Python courses and create a study plan",lines=2)
            with gr.Row():
                submit=gr.Button("Ask",variant="primary")
                reset=gr.Button("Reset conversation")
            output=gr.HTML()
            gr.on(triggers=[submit.click,query.submit],fn=ask,inputs=[query,state,transcript],outputs=[output,state,transcript,query],concurrency_limit=1)
            reset.click(lambda:("",{},[],""),outputs=[output,state,transcript,query],queue=False)
        with gr.Tab("Original semantic search"):
            build_demo(engine).render()
    return demo.queue(max_size=16,default_concurrency_limit=1)

if __name__=="__main__":
    from sentence_transformers import CrossEncoder
    engine=CourseSearch(load_catalog(Path(__file__).with_name("course_catalogue.csv")))
    reranker=CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2",device="cpu")
    build_advanced(engine,reranker).launch()
