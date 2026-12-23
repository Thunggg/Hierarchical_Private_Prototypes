# Figure quality audit

Final previews are rendered from the anonymized PDF at 150 dpi. The 15 reference figure-page previews were inspected at full size or via contact sheets, including both main figures at full size. The comparison reproduced the sources' emphasis on short panel labels, routed connectors, consistent encoding and direct captions. It used original diagrams.

| Figure and source | Page and width | Icons | Arrow routing and overlap | Print size and grayscale | Caption and preview | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Fig. 1, `fig_overview.tex` | 2, full width | None | Short anchors and separate rows. No arrow crosses text or a node. Two-line input labels leave room below the headings | Footnote-size node labels. Dotted failure and solid proposed flow remain distinct in grayscale | Bold first sentence explains the role of ancestor back-off. PNG inspected and compared with #23734 Fig. 1 and #52687 Fig. 1 | Pass |
| Fig. 2, `fig_pipeline.tex` | 4, full width | None | Routed observer and return paths occupy separate lanes. Shortened labels prevent contact with neighboring boxes | Footnote-size labels, visible trust boundary and differentiated line patterns | Bold first sentence identifies the single release. PNG inspected and compared with #23734 Fig. 1 | Pass |
| Fig. 3, `fig_theory_dependencies.tex` | 12, full appendix width | None | Vertical and horizontal links are separated. Expanded row gaps keep arrowheads off node boundaries and labels | Four labeled columns and a common reading direction distinguish roles in grayscale | Bold lead connects release covariance with theory. PNG inspected against both anchor diagrams | Pass |
| Fig. 4, `fig_experimental_setup.tex` | 13, full appendix width | None | Setting input rerouted between columns and clear of the encoder box. No text crossing | Footnote-size labels, consistent symbols and dashed controls | Bold lead identifies shared features and matched privacy. PNG inspected and compared with the anchor workflows | Pass |
| Fig. 5, `pgfplots_results.tex` | 15, full appendix width | None | No connectors cross text. Each placeholder was rewrapped and set on a white backdrop | Footnote-size axes. In the populated layout, markers and varying line patterns reinforce colors | Bold lead explains the purpose of the three sweeps. PNG inspected and compared with #23734 Figs. 2–4 and #52687 Fig. 2 | Pass for placeholder rendering |

The populated CSV path was also built in an isolated temporary project for layout verification. Its test fixture is outside the delivered manuscript project. Actual benchmark plots will need reinspection when populated.

