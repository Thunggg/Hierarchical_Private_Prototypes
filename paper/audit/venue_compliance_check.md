# ICML 2027 venue check

The manuscript uses the official [ICML 2027](https://icml.cc/Conferences/2027/CallForPapers) LaTeX kit. The archive's SHA-256 is `52384A2A4F32E562755E44CED55A58F857F8706425F2F04904190F613531801E`. All five copied style files were checked byte-for-byte against the archive.

| Check | Outcome |
| --- | --- |
| Official kit and default anonymous article style | Pass. Official `icml2027.sty`, `icml2027.bst`, `algorithm.sty`, `algorithmic.sty` and `fancyhdr.sty` |
| US letter, two columns, 10 pt Times template and running title | Pass. Main body uses untouched style geometry. Appendices are single column |
| Embedded fonts | Pass. `pdffonts` reports embedded Type 1 fonts |
| Main-body length | Pass. Main text spans 6 pages against the 8-page cap. Impact, disclosure, references and appendices are excluded. Total PDF is 16 pages |
| Single PDF with appendices after references | Pass |
| Anonymity | Pass. PDF author field is “Anonymous Authors.” Anonymous template correspondence and institution are placeholders. The submission PDF contains no author identity, acknowledgement, grants, or identifying project links |
| Impact Statement and AI Disclosure Statement | Present before references. Both are excluded from the cap. Author verification and disclosure review remain open |
| Natbib and official bibliography style | Pass. All 45 citation keys resolve |
| Captions and figure sizes | Pass. Figure captions below and table captions above. Body overview and pipeline are two-column floats at text width. Figure 1 is on p. 2 |
| Abstract | Pass against the official example. Five sentences in one paragraph. The earlier stylistic target of about nine sentences yields to the current example |
| PDF file size | Pass. Under 1 MB, below the limits stated on both the official author page and example |
| Build | Pass. `latexmk -pdf` finished without LaTeX errors, unresolved references or citations, duplicate labels, or overfull boxes. Ordinary underfull notices remain. MiKTeX reports a maintenance notice about update checks |
| Filing requirements | Pending author action. Submission portal metadata, contribution type, final evidence, AI verification, eligibility and reviewer obligations |

| Section or item | First page |
| --- | ---: |
| Abstract and Introduction | 1 |
| Related Work | 2 |
| Preliminaries and Problem Setup | 2 |
| Hierarchical Private Prototypes | 3 |
| Theoretical Analysis | 3 |
| Experiments | 5 |
| Discussion and Limitations | 6 |
| Conclusion | 6 |
| Impact Statement | 6 |
| AI Disclosure Statement | 6 |
| References | 6 |
| Appendix A, Proofs | 10 |
| Appendix B, Additional Experiments | 11 |
| Appendix C, Implementation Details | 15 |

The call specifies January 14 and January 22, 2027 at 11:59 p.m. Anywhere on Earth for abstracts and papers respectively. Recheck submission-system directives and quota or reviewer requirements before filing. [Author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) · [Official example](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf) · [AI disclosure policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)

