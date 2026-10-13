"""Execute pinned official GearNet class bodies without importing TorchDrug.

This is an equation oracle, not a replacement TorchDrug installation. The
official class bodies are read unchanged; native scatter/sparse constructors,
minimal graph metadata and parameter-free readout replace package facilities.
"""
from __future__ import annotations

import ast
from collections.abc import Sequence
import math
from pathlib import Path
import types

import torch
from torch import nn
from torch.nn import functional as F

from .gearnet_pyg import GearGraph

ROOT = Path(__file__).resolve().parents[2]


def scatter_add(source, index, dim=-1, out=None, dim_size=None):
    if out is not None:
        raise NotImplementedError("Oracle only supports out=None")
    dim %= source.ndim
    shape = list(source.shape)
    shape[dim] = int(index.max())+1 if dim_size is None and len(index) else int(dim_size or 0)
    output = source.new_zeros(shape)
    return output.index_add_(dim, index, source)


def meshgrid(left, left_sizes, right, right_sizes):
    if not left_sizes.eq(1).all() or not right_sizes.eq(1).all():
        raise ValueError("Oracle facade supports oneCA per observed residue")
    return left, right


class Registry:
    @staticmethod
    def register(name):
        return lambda value: value


class SumReadout(nn.Module):
    def forward(self, graph, values):
        return scatter_add(values, graph.node2graph, dim=0, dim_size=graph.batch_size)


def execute_classes(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    if len(selected) != len(names):
        raise ValueError("Pinned official class names not found")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)


def reference_namespace(radius_edges, knn_edges):
    """Raw neighborhoods come from official torch-cluster, shared by both sides."""
    namespace = dict(torch=torch, nn=nn, F=F, math=math, Sequence=Sequence, R=Registry,
        scatter_add=scatter_add, checkpoint=torch.utils.checkpoint,
        core=types.SimpleNamespace(Configurable=type("Configurable", (), {})),
        utils=types.SimpleNamespace(sparse_coo_tensor=torch.sparse_coo_tensor),
        functional=types.SimpleNamespace(one_hot=F.one_hot, variadic_meshgrid=meshgrid),
        data=types.SimpleNamespace(Protein=types.SimpleNamespace(residue2id=dict.fromkeys(range(20))),
            PackedProtein=GearGraph, PackedMolecule=type("PackedMolecule", (), {})),
        radius_graph=lambda *args, **kwargs: radius_edges,
        knn_graph=lambda *args, **kwargs: knn_edges)
    directory = ROOT/"tmp/reference-torchdrug/torchdrug"
    execute_classes(directory/"layers/conv.py", {"MessagePassingBase", "RelationalGraphConv", "GeometricRelationalGraphConv"}, namespace)
    namespace["layers"] = types.SimpleNamespace(GeometricRelationalGraphConv=namespace["GeometricRelationalGraphConv"],
        SumReadout=SumReadout, MeanReadout=SumReadout)
    execute_classes(directory/"layers/geometry/graph.py", {"GraphConstruction", "SpatialLineGraph"}, namespace)
    namespace["layers"].SpatialLineGraph = namespace["SpatialLineGraph"]
    execute_classes(directory/"layers/geometry/function.py", {"SequentialEdge", "SpatialEdge", "KNNEdge"}, namespace)
    execute_classes(directory/"models/gearnet.py", {"GeometryAwareRelationalGraphNeuralNetwork"}, namespace)
    # Bind the original line-graph method to reference graph instances only.
    tree = ast.parse((directory/"data/graph.py").read_text())
    graph_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Graph")
    method = next(node for node in graph_class.body if isinstance(node, ast.FunctionDef) and node.name == "line_graph")
    namespace["Graph"] = GearGraph
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(directory/"data/graph.py"), "exec"), namespace)
    return namespace


def reference_graph(graph, radius_edges, knn_edges):
    namespace = reference_namespace(radius_edges, knn_edges)
    empty = GearGraph(torch.empty((0, 3), dtype=torch.long), num_node=graph.num_node,
        node_position=graph.node_position, residue_type=graph.residue_type, node_feature=graph.node_feature)
    constructor = namespace["GraphConstruction"](edge_layers=nn.ModuleList([
        namespace["SequentialEdge"](max_distance=2), namespace["SpatialEdge"](radius=10., min_distance=5),
        namespace["KNNEdge"](k=10, min_distance=5)]), edge_feature="gearnet")
    result = constructor(empty)
    result.line_graph = types.MethodType(namespace["line_graph"], result)
    return namespace, result


def reference_model(namespace):
    return namespace["GeometryAwareRelationalGraphNeuralNetwork"](input_dim=21, hidden_dims=[512]*6,
        num_relation=7, edge_input_dim=59, num_angle_bin=8, short_cut=True, batch_norm=True,
        concat_hidden=True, readout="sum")
