# Notation consistency check

- The method uses v for nodes and ℓ for depth. A has |V| rows and K columns, where K is the number of labels. W is |V| by |V| and B is K by K. Frontiers are padded. Evaluation uses original node paths.
- S and n are true feature sums and counts, Y and N are raw measurements, and hats indicate reconciliation. Signed counts satisfy consistency and are floored only in prototypes. The mean μᵥ is defined for positive support.
- ρ and ρₗ are zCDP budget and depth shares. ε and δ are approximate-DP parameters. α is a probability over release noise. The experiment fixes R=1.
- The allocation cₖ is a dimensionless budget coefficient, while cᵥ in the method is a count confidence radius. They appear in separate contexts. The scalar two-pass notation is local to the implementation appendix.
- The notation table defines the vector and scalar symbols used in the algorithm and proofs.

