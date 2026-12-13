# Amman RAG Sample Dataset — Cedar & Cardamom Café

A fictional Amman café knowledge base for building and evaluating a Retrieval-Augmented Generation (RAG) system.

## Documents
1. Employee handbook
2. Attendance and leave
3. IT and data security
4. Equipment and food safety
5. Customer service and delivery
6. Menu and pricing
7. Scheduling and payroll
8. FAQ and contacts

## RAG experiments
- Load each Markdown file as a separate source.
- Chunk by headings and paragraphs; compare with fixed-size chunking.
- Preserve metadata: `source_file`, `section`, `document_type`, `location`.
- Try chunk sizes of 300–600 tokens with overlap.
- Test cross-document retrieval, multi-hop questions, arithmetic, and abstention.

## Important source distinction
The café, company policies, branch addresses, vendor, contact details, operating hours, and menu prices are invented training data. They do not describe a real Amman business.

A few paragraphs summarize selected provisions from the Ministry of Labour's published English version of Jordan Labour Law No. 8 of 1996 with amendments shown in that document. They are included as study material, not legal advice. Verify current legislation and official guidance before using legal information in real decisions.

Primary legal source:
https://www.mol.gov.jo/ebv4.0/root_storage/en/eb_list_page/final_labor_law_%28with_2023_amendments%29_qa_%282%29.pdf
