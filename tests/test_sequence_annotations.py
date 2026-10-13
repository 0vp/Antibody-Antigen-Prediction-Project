import torch

from gnn_extensions.sequence_annotations import annotate, sequence_relations


def test_annotation_preserves_unfiltered_sequence_gaps_and_chain_membership():
    raw = dict(seqres=dict(ag={"X": "ACDEFG"}, ab=dict(H="ACD", L="EFG")),
               mapping=dict(ag=dict(seqres2surf=[1, 0, 0, 1, 0, 1]),
                            ab=dict(seqres2cdr=[0, 0, 1, 1, 0, 0])))
    annotation = annotate(raw)
    assert annotation["seqpos_g"] == [0, 3, 5]
    assert annotation["seqpos_b"] == [2, 0]
    assert annotation["chain_b"] == [0, 1]
    assert annotation["full_seqindex_b"] == [2, 3]
    # Adjacent filtered nodes0/1 are actually three sequence positions apart.
    relation = sequence_relations(torch.tensor(annotation["seqpos_g"]), torch.tensor(annotation["chain_g"]),
                                  torch.tensor([[0, 1], [1, 2]]))
    assert relation.tolist() == [0, 2]
    # Concatenated H/L positions are adjacent, but not a peptide bond.
    relation = sequence_relations(torch.tensor(annotation["seqpos_b"]), torch.tensor(annotation["chain_b"]),
                                  torch.tensor([[0], [1]]))
    assert relation.tolist() == [0]


def test_relation_uses_absolute_gap_and_ignores_supervision_fields():
    positions = torch.tensor([0, 1, 3, 8])
    edges = torch.tensor([[0, 1, 1, 2, 3], [1, 0, 2, 1, 0]])
    assert sequence_relations(positions, torch.zeros(4, dtype=torch.long), edges).tolist() == [1, 1, 2, 2, 0]
