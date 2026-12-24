# Worked-example extraction

**How can a tutor tell a solved example from an exercise a student should attempt?** I built a Python pipeline that reads mathematical exercise sheets and solutions, separates statements from worked steps, and connects each record to a concept index.

### From a PDF to a teaching resource

| Stage | What the code does |
| --- | --- |
| [Document classification](src/kg3.py#L441) | Look for cues that distinguish exercise sheets and solutions. |
| [Segmentation](src/kg3.py#L465) | Locate exercise boundaries and group relevant blocks. |
| [Record extraction](src/kg3.py#L596) | Separate the problem statement, equations, worked steps and answer when available. |
| [Quality checks](src/kg3.py#L852) | Flag short or noisy statements, missing solution steps and insufficiently grounded records. |
| [Pack writing](src/kg3.py#L873) | Save examples and source links for use by the [tutor](https://github.com/tahahdsouhail/multimodal-adaptive-intelligent-tutoring-system/blob/main/src/kg_provider_6_1.py#L177). |

### What the saved outputs contain

| Snapshot | Source PDFs | Worked examples | Practice items | Source links |
| --- | ---: | ---: | ---: | ---: |
| A | 7 | 5 | 14 | 50 |
| B | 5 | 4 | 10 | 35 |

Every example in each snapshot has at least one source link, and each link points to an existing example ID. The snapshots may overlap. These counts describe coverage and internal consistency. Verifying mathematical correctness would require reviewing each extracted step against its source.

### Use your own documents

The [command-line interface](src/kg3.py#L1125) takes PDF files or directories, a destination and a theory pack produced by the [knowledge extraction project](https://github.com/tahahdsouhail/knowledge-graph-extraction). Keep the three source files together. Choose a compatible PDF backend such as PyMuPDF4LLM or Marker. An optional OCR index constrains extraction to vetted Markdown.

    python src/kg3.py --help
    python src/kg3.py --input exercises.pdf --theory-pack theory/tutor_ready.json --out examples --pdf-extractor pymupdf4llm

The release contains the original extractor, shared theory helpers and data contracts. It excludes source PDFs, document paths and verbatim solution packs.

---

[Taha Souhail Haddaoui](https://github.com/tahahdsouhail) · [Research portfolio](https://tahahdsouhail.github.io/research/#examples) · [Academic CV](https://tahahdsouhail.github.io/research/Haddaoui_Research_CV.pdf)
