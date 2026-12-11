from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
import torch.nn as nn
from torch.nn import GRUCell, Linear, Parameter

from torch_geometric.nn import GATConv, MessagePassing, global_add_pool
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import Adj, OptTensor
from torch_geometric.utils import softmax

import pickle
class NumpyCompatUnpickler(pickle.Unpickler):
    """
    A pickle.Unpickler that remaps numpy._core.* → numpy.core.* under the hood.
    """
    def find_class(self, module, name):
        # Redirect any numpy._core references to numpy.core
        if module.startswith("numpy._core"):
            new_mod = module.replace("numpy._core", "numpy.core")
            mod = __import__(new_mod, fromlist=[name])
            return getattr(mod, name)
        # Otherwise default behavior
        return super().find_class(module, name)

def load_scalers_robust(path: str):
    """
    Load a pickled object (e.g. sklearn scalers) even if
    it was written against a newer numpy that stored things under
    numpy._core.* internally.
    """
    with open(path, "rb") as f:
        unpickler = NumpyCompatUnpickler(f)
        return unpickler.load()

def create_dense_block(config_dict):
    if type(config_dict) is not dict:
        print("config_dict in create_dense_block is not a valid type")
        exit(1)
    layers = nn.ModuleList()
    in_dim = config_dict['input_dim']  
    for i, out_dim in enumerate(config_dict['neurons']):
        activation=config_dict['activations'][i]
        dropout=config_dict['dropout'][i]
        
        layers.append(nn.Linear(in_dim, out_dim))
        if config_dict['use_BatchNorm'] is True:
            layers.append(nn.BatchNorm1d(out_dim))  # Consider position. BatchNorm improves stability, caution with ReLU/SeLU
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        if activation is not None:
            assert isinstance(activation, nn.Module), "Activation must be a torch.nn.Module."
            layers.append(activation)
        in_dim = out_dim  # Update input dimension for next layer
    return layers


def scale_feats(data,scalers):
    x_orig = data.x
    x      = x_orig.clone()    # avoid in‑place weirdness
    

    # --- extras ---
    if scalers["extras_cols"] is not None:
        e_idx = scalers["extras_cols"]
        extras = x_orig[:, e_idx].numpy()     # (natoms, nextras)
        extras = scalers["extras_scaler"].transform(extras)
        x[:, e_idx] = torch.tensor(extras, dtype=x.dtype)
    
    
    e_zindo_S = scalers["E_zindo"].transform(data.e_zindo.numpy().reshape(-1, 1))
    e_zindo_S = torch.tensor(e_zindo_S, dtype=data.e_zindo.dtype)

    return x, e_zindo_S


class GATEConv(MessagePassing):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__(aggr='add', node_dim=0)

        self.dropout = dropout

        self.att_l = Parameter(torch.empty(1, out_channels))
        self.att_r = Parameter(torch.empty(1, in_channels))

        self.lin1 = Linear(in_channels + edge_dim, out_channels, False)
        self.lin2 = Linear(out_channels, out_channels, False)

        self.bias = Parameter(torch.empty(out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.att_l)
        glorot(self.att_r)
        glorot(self.lin1.weight)
        glorot(self.lin2.weight)
        zeros(self.bias)

    def forward(self, x: Tensor, edge_index: Adj, edge_attr: Tensor) -> Tensor:
        # edge_updater_type: (x: Tensor, edge_attr: Tensor)
        alpha = self.edge_updater(edge_index, x=x, edge_attr=edge_attr)

        # propagate_type: (x: Tensor, alpha: Tensor)
        out = self.propagate(edge_index, x=x, alpha=alpha)
        out = out + self.bias
        return out

    def edge_update(self, x_j: Tensor, x_i: Tensor, edge_attr: Tensor,
                    index: Tensor, ptr: OptTensor,
                    size_i: Optional[int]) -> Tensor:
        x_j = F.leaky_relu_(self.lin1(torch.cat([x_j, edge_attr], dim=-1)))
        alpha_j = (x_j @ self.att_l.t()).squeeze(-1)
        alpha_i = (x_i @ self.att_r.t()).squeeze(-1)
        alpha = alpha_j + alpha_i
        alpha = F.leaky_relu_(alpha)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha

    def message(self, x_j: Tensor, alpha: Tensor) -> Tensor:
        return self.lin2(x_j) * alpha.unsqueeze(-1)

# 


    
class AttentiveFP_zindo_rdf_joint_dense_G(torch.nn.Module): #################################################
    def __init__(self,
                 target_out_channels: int,
                 gnn_cfg:dict,
                 dense_final_cfg:dict,
                 add_residual:False
                 ):
        super().__init__()
        self.add_residual=add_residual

        # GNN config params
        self.in_channels = gnn_cfg['gnn_in_channels']
        self.hidden_channels = gnn_cfg['gnn_hidden_channels']
        self.gnn_out_channels = gnn_cfg['gnn_out_channels']
        self.edge_dim = gnn_cfg['gnn_edge_dim']
        self.num_layers = gnn_cfg['gnn_num_layers']
        self.num_timesteps = gnn_cfg['gnn_num_timesteps']
        self.dropout = gnn_cfg['gnn_dropout']
        
        
        # Original layers
        self.lin1 = Linear(self.in_channels, self.hidden_channels)
        self.gate_conv = GATEConv(self.hidden_channels, self.hidden_channels, self.edge_dim, self.dropout)
        self.gru = GRUCell(self.hidden_channels, self.hidden_channels)
        self.atom_convs = torch.nn.ModuleList()
        self.atom_grus = torch.nn.ModuleList()
        
        for _ in range(self.num_layers - 1):
            self.atom_convs.append(GATConv(self.hidden_channels, self.hidden_channels, dropout=self.dropout,
                                           add_self_loops=False, negative_slope=0.01))
            self.atom_grus.append(GRUCell(self.hidden_channels, self.hidden_channels))
        self.mol_conv = GATConv(self.hidden_channels, self.hidden_channels, dropout=self.dropout,
                                 add_self_loops=False, negative_slope=0.01)
        self.mol_conv.explain = False  # (AttentiveFP specific: no explain for global pooling)
        self.mol_gru = GRUCell(self.hidden_channels, self.hidden_channels)
        

        gnn_final_layers= create_dense_block(gnn_cfg['gnn_final_dense_cfg'])
        self.final_gnn_dense= nn.Sequential(*gnn_final_layers)


            
        # ---- Dense block creation ----
        self.zindo_res = Linear(1, 1) # Residual connection


        final_block_layers = create_dense_block(dense_final_cfg)
        final_block_layers.append(Linear(dense_final_cfg["neurons"][-1], target_out_channels)) # Final linear output layer
        self.final_dense_block=nn.Sequential(*final_block_layers) # convert module list to sequential object for forward
        self.reset_parameters()  # Initialize weights (modify this to include new layers if defined manually)

    def reset_parameters(self):
        # Reset parameters of all layers (extend to new layers as well)

        self.lin1.reset_parameters()
        self.gate_conv.reset_parameters()
        self.gru.reset_parameters()
        for conv, gru in zip(self.atom_convs, self.atom_grus):
            conv.reset_parameters()
            gru.reset_parameters()
        self.mol_conv.reset_parameters()
        self.mol_gru.reset_parameters()
        self.zindo_res.reset_parameters()
        

    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                batch: torch.Tensor, e_zindo: torch.Tensor, rdf: torch.Tensor) -> torch.Tensor:

        # ---- Original AttentiveFP message passing (atom and bond updates) ----
        # Atom embedding and first graph attention layer
        x = F.leaky_relu_(self.lin1(x))
        h = F.elu_(self.gate_conv(x, edge_index, edge_attr))
        h = F.dropout(h, p=self.dropout, training=self.training)
        x = self.gru(h, x).relu_()
        # Additional GNN layers (atom_convs and atom_grus)
        for conv, gru in zip(self.atom_convs, self.atom_grus):
            h = conv(x, edge_index)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = gru(h, x).relu()
        # ---- Global pooling and iterative refinement (molecule-level embedding) ----
        out = global_add_pool(x, batch)          # sum pool node features to get graph embedding
        out = F.relu(out)                        # activation on pooled embedding
        # Iterative refinement of molecule embedding using attention mechanism
        row = torch.arange(batch.size(0), device=batch.device)  # (for creating mol->atom index)
        mol_edge_index = torch.stack([row, batch], dim=0)       # shape [2, batch_size]
        for t in range(self.num_timesteps):
            # Attention-based update of global embedding
            h = F.elu_(self.mol_conv((x, out), mol_edge_index))
            h = F.dropout(h, p=self.dropout, training=self.training)
            out = self.mol_gru(h, out).relu_()
        # Apply dropout to the final molecule embedding as in original model
        out = F.dropout(out, p=self.dropout, training=self.training)
        
        gnn_out=self.final_gnn_dense(out)
    
        dense_in=torch.cat((gnn_out, e_zindo, rdf), dim=1)
        pred = self.final_dense_block(dense_in)
        
        if self.add_residual is True:
            pred = pred + self.zindo_res(e_zindo)

        return pred
    
