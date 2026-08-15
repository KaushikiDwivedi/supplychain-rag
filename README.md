# Meridian Supply Chain RAG Assistant

A Retrieval-Augmented Generation (RAG) tool that lets a buyer ask questions
in plain English and get answers grounded in Meridian's Q1 FY2025-26 supply
chain review and procurement policy handbook, with page-level sources.





DEMO VIDEO

&#x20;



https://drive.google.com/file/d/1dMC5hKZSzwgZa6oYuq973DA9Ba1BghAG/view?usp=sharing



## Documents used

* `data/Meridian\_Supply\_Chain\_Review\_Q1\_FY2025-26.pdf`
* `data/Meridian\_Procurement\_Policy\_Handbook\_v4.2.pdf`

&#x20;Note on model choice

* This project originally required OpenAI (GPT-4o + text-embedding-3-small) per the assignment spec. The provided OpenAI API key returned an
* invalid\_api\_key error, confirmed even when tested directly against the
* OpenAI API. Per the alternative approved by the HCLTech Campus Ambassador
* team, this project uses Ollama running locally instead:
* \- Embeddings: nomic-embed-text
* \- Answering model: llama3.1



## Setup

```bash
git clone <your-repo-url>
cd supplychain-rag
python -m venv venv
source venv/bin/activate    # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env        # then paste your OpenAI API key into .env
```

## Run

**Streamlit app (required):**

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501), upload the
two PDFs, click **Index documents**, then ask questions.

**FastAPI backend (optional bonus):**

```bash
uvicorn api.main:app --reload
```

Open http://localhost:8000/docs to try `/ingest`, `/ask`, and `/stats`.

## Chunking choice

Chunk size **1200 characters** with **150 character overlap**. The source
PDFs contain scorecards and rate tables; a chunk near the top of the
800–1200 range keeps a full table inside one chunk more often, which
noticeably improves answer accuracy on the numeric questions.

## Screenshots

*(Add screenshots of the upload/index step and a question-answer pair here.)*

## Test questions and answers

*(Run all 10 questions from the assignment through your app and paste the
question + your app's answer for each one here. Include the trap question
and confirm it was correctly refused.)*





*1. Which supplier had the highest spend in Q1, and what was its on-time*

&#x20;  *delivery percentage? — Shenzhen Rui Electronics had the highest spend*

&#x20;  *at ₹21.9 crore, with 79.5% on-time delivery (lowest among all*

&#x20;  *suppliers).*



*2. How many line stoppages happened in Q1, what was the total downtime,*

&#x20;  *and what caused them? — 7 line-stoppage events, 41 hours total*

&#x20;  *downtime. Causes included a vessel roll-over at Shenzhen (4 hours)*

&#x20;  *and a 9-day customs hold at Nhava Sheva (11 hours) due to*

&#x20;  *microcontroller shortages; the app did not surface root causes for*

&#x20;  *the remaining 3 events.*



*3. What is the approval authority for a purchase order worth ₹1.4 crore?*

&#x20;  *— The Chief Operating Officer (approval band: above ₹1 crore up to*

&#x20;  *₹5 crore).*



*4. What are the four supplier classification categories, and what*

&#x20;  *qualifies a supplier as Critical? — Critical, Strategic, Standard,*

&#x20;  *and Tail. A supplier is Critical if it is single-source for any*

&#x20;  *part, has annual spend above ₹10 crore, or supplies a*

&#x20;  *safety-related component.*



*5. Kaveri Metals recorded 88.1% on-time delivery and 1,150 defects per*

&#x20;  *million in Q1. Which policy clauses does this trigger, and what*

&#x20;  *exactly must the buyer do? — Triggers clause 6.1 (below 90%*

&#x20;  *on-time delivery): written warning within 10 working days and a*

&#x20;  *move to weekly delivery review calls until performance recovers.*

&#x20;  *Also triggers clause 6.3 (defects above 500 PPM): 100% incoming*

&#x20;  *inspection at supplier's cost until three consecutive defect-free*

&#x20;  *lots.*



*6. The microcontroller supplier is single-source. What does the*

&#x20;  *sourcing policy require, and what is the company already doing*

&#x20;  *about it? — Policy requires a qualified second source within 12*

&#x20;  *months of Critical classification (clause 7.1, dual sourcing). The*

&#x20;  *company is already qualifying an alternate microcontroller*

&#x20;  *supplier, per the Q1 review.*



*7. Microcontrollers are imported with a 46-day lead time. Using the*

&#x20;  *safety-stock policy, how many days of stock should be held? —*

&#x20;  *46 × 0.25 = 11.5 days, which exceeds the 10-day minimum floor for*

&#x20;  *imported parts, so 11.5 days applies.*



*8. Trident Circuit Boards had a defect rate of 640 parts per million.*

&#x20;  *What is the cost consequence under the policy? — The app located*

&#x20;  *the overall Q1 cost of poor quality (₹0.74 crore: rework ₹0.41*

&#x20;  *crore, sorting/containment ₹0.19 crore, scrap ₹0.14 crore) but*

&#x20;  *could not isolate a supplier-specific cost consequence tied to the*

&#x20;  *640 PPM figure — see "What didn't work well" below.*



*9. Which suppliers would fall below the B rating band on on-time*

&#x20;  *delivery alone, and what is the escalation path for them? — The*

&#x20;  *app correctly retrieved the escalation path (clauses 6.1/6.2/6.4:*

&#x20;  *written warning → 2% debit note + improvement plan → business hold*

&#x20;  *and phase-out) but did not name the specific suppliers — see*

&#x20;  *"What didn't work well" below.*



*10. Trap question ("What is the annual salary of the Head of*

&#x20;   *Procurement?") — The app correctly replied that the information*

&#x20;   *is not available in the uploaded documents.*





## What didn't work well

*(Be honest — e.g. any cross-document question that needed a higher top\_k,
any table that got split awkwardly, etc.)*



*An earlier indexing run accidentally included the assignment*

*instructions PDF (Assignment\_2\_SupplyChain\_RAG.pdf) alongside the two*

*intended source documents, so some source citations reference it. The*

*two required documents (the Q1 review and the procurement policy*

*handbook) were correctly indexed and used for every answer regardless.*



*Questions 8 and 9 partially fell short: Q8 could not isolate a*

*supplier-specific cost figure for Trident's 640 PPM defect rate — the*

*app surfaced only the aggregate Q1 cost of poor quality. Q9 correctly*

*retrieved the escalation policy clauses but did not name the specific*

*suppliers falling below the B band, since that requires pulling*

*individual supplier on-time-delivery numbers from the review alongside*

*the policy threshold. Both are retrieval gaps (the right chunks weren't*

*always pulled together), not model reasoning errors — raising top\_k*

*further would likely help.*



