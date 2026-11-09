"""Reading the released, unlabeled pdb_redo atomic graphs.

This layer converts release dictionaries into validated typed views and streams them by
split. It never reads labels, embeddings, CDR annotations, augmentations or any
``sabdab2`` artifact, and it refuses the withheld ``test`` split.
"""
