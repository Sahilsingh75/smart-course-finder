"""Public Gradio demo for finding courses across providers."""

from html import escape
from pathlib import Path
from textwrap import shorten

import gradio as gr

from search import (
    ACCESS_LABELS, ALL_ACCESS, ALL_LEVELS, ALL_PROVIDERS, LEVELS, MAX_RESULTS,
    MODEL_NAME, CourseSearch, Match, load_catalog,
)


ROOT = Path(__file__).resolve().parent
EXAMPLES = [
    "I'm new to Python and want to analyze data",
    "I want to learn how to recognize and prevent cyber attacks",
    "Help me understand budgeting and financial statements",
]

EMPTY_RESULTS = '<p class="empty-state">Search for a topic or choose an example to get started.</p>'


def result_card(match: Match) -> str:
    course = match.course
    meta = []
    if course.price and course.price.casefold() != "free":
        meta.append(course.price)
    meta.extend(label for label in (course.institution, course.category, course.duration, course.lessons) if label)
    if course.level in LEVELS:
        meta.append(course.level)
    if course.rating is not None:
        meta.append(f"{course.rating:g}/5 rating")
    details = "".join(f"<li>{escape(label)}</li>" for label in meta)
    name = escape(course.name)
    description = escape(shorten(course.description, width=330, placeholder="…"))
    description_html = f"<p>{description}</p>" if description else ""
    access = escape(ACCESS_LABELS[course.access])
    return f"""
    <article class="course-card">
      <div class="course-card-head">
        <span class="course-provider">{escape(course.provider)}</span>
        <span class="course-access">{access}</span>
      </div>
      <h3>{name}</h3>
      <ul class="course-meta">{details}</ul>
      {description_html}
      <a class="course-link" href="{escape(course.url, quote=True)}" target="_blank"
         rel="noopener noreferrer" aria-label="Open {name} on {escape(course.provider)}">Open course ↗</a>
    </article>"""


def build_demo(engine: CourseSearch) -> gr.Blocks:
    providers = sorted({course.provider for course in engine.courses}, key=str.casefold)

    def run_search(query, level, min_rating, limit, provider=ALL_PROVIDERS, access=ALL_ACCESS):
        try:
            matches, eligible = engine.search(query, level, min_rating, limit, provider, access)
        except ValueError as error:
            return f'<p class="empty-state" role="status">{escape(str(error))}</p>'
        if not matches:
            return '<p class="empty-state" role="status">No courses match these filters. Try broadening them.</p>'
        cards = "".join(result_card(match) for match in matches)
        return f'<p class="results-summary" role="status">Showing {len(matches)} of {eligible} eligible courses</p>{cards}'

    with gr.Blocks(title="Multi-Provider Course Search", analytics_enabled=False) as demo:
        gr.HTML(f"""
        <header class="search-hero">
          <h1>Multi-Provider Course Search</h1>
          <p>Search {len(engine.courses):,} course listings across {len(providers)} providers.</p>
        </header>
        """)
        with gr.Row(elem_classes="search-workspace"):
            with gr.Column(scale=4, min_width=280, elem_classes="search-controls"):
                query = gr.Textbox(
                    label="What do you want to learn?",
                    placeholder="I’m new to Python and want to analyze data",
                    lines=2,
                    max_lines=4,
                )
                with gr.Row():
                    provider = gr.Dropdown([ALL_PROVIDERS, *providers], value=ALL_PROVIDERS, label="Provider")
                    access = gr.Dropdown(
                        [(ALL_ACCESS, ALL_ACCESS), *((label, key) for key, label in ACCESS_LABELS.items())],
                        value=ALL_ACCESS, label="Access",
                    )
                search = gr.Button("Search courses", variant="primary")
                with gr.Accordion("More filters", open=False):
                    level = gr.Dropdown([ALL_LEVELS, *LEVELS], value=ALL_LEVELS, label="Level")
                    rating = gr.Dropdown([0, 3, 3.5, 4, 4.5, 5], value=0, label="Minimum rating", info="0 includes unrated courses.")
                    limit = gr.Slider(1, MAX_RESULTS, value=5, step=1, label="Results")
                gr.Examples(EXAMPLES, inputs=query, label="Example searches")
            with gr.Column(scale=6, min_width=300, elem_classes="results-panel"):
                gr.HTML('<h2 class="results-heading">Course matches</h2>')
                results = gr.HTML(EMPTY_RESULTS, elem_id="course-results")
        with gr.Accordion("How search works", open=False):
            gr.Markdown(
                f"""**Text query → BGE embedding → FAISS ranking → filtered course results**

The app embeds course titles, categories, and available skills or descriptions at startup using `{MODEL_NAME}`.
Each search embeds your query with the same model and ranks courses by cosine similarity.
Provider, access, level, and rating determine eligibility before the app takes the requested number of results.

The catalogue is a snapshot of public listings. Access and prices are shown when verified from the source. Availability and fees may change."""
            )
        gr.on(
            triggers=[query.submit, search.click],
            fn=run_search,
            inputs=[query, level, rating, limit, provider, access],
            outputs=results,
            api_name="search_courses",
            concurrency_limit=1,
        )
    return demo.queue(max_size=32, default_concurrency_limit=1)


if __name__ == "__main__":
    search_engine = CourseSearch(load_catalog(ROOT / "course_catalogue.csv"))
    build_demo(search_engine).launch(
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=(ROOT / "styles.css").read_text(encoding="utf-8"),
        footer_links=["api", "gradio"],
    )
