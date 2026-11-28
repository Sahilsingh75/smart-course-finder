---
title: Multi-Provider Course Search
emoji: 🐨
colorFrom: green
colorTo: green
sdk: gradio
sdk_version: 6.7.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# Multi-Provider Course Search

Describe what you want to learn and search 4,290 course listings from Analytics Vidhya, Coursera, edX, Great Learning Academy, NPTEL, and Simplilearn SkillUp. Try **I am new to Python and want to analyze data**, then filter by provider, access, level, or rating.

The app uses [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), a published English retrieval model. It embeds titles, categories, and available skills or descriptions, and applies BGE's retrieval instruction to the query. An exact FAISS index ranks matches by cosine similarity. Filters determine which matches are eligible for the requested number of results.

`course_catalogue.csv` is a snapshot collected from public catalogue pages on November 28, 2026. Each row carries its provider, course URL, and source page. The snapshot includes free courses, paid courses, and paid subscription listings. Access is marked unverified when the source does not establish it. Inferred categories are labelled in `category_basis`. Check the provider for current enrollment terms.

## Run locally

With Python 3.11, install `requirements.txt`, then run `python app.py`. The first run downloads the public embedding model. No API key is needed.

## Embed on a portfolio

Use the [direct Space URL](https://sahil7505-smartcoursesearch.hf.space) for an **Open live demo** link, or its documented iframe embed if you want search inline. The Space still hosts and runs the application.
