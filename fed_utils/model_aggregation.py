from peft import (
    set_peft_model_state_dict,
    get_peft_model_state_dict,
)
from peft.utils.merge_utils import dare_ties
import torch
import numpy as np
import os
import logging
import math
from torch.nn.functional import normalize
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime
from scipy.optimize import linear_sum_assignment


logger = logging.getLogger(__name__)


def compute_layer_frechet_variance(
    client_weights_list: List[Dict[str, torch.Tensor]],
    rank: Optional[int] = None,
    lowrank_q: Optional[int] = 50,
    device: str = "cpu",
    use_lowrank: bool = True,
    base_weights: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    if len(client_weights_list) < 2:
        return {}, {}
    
    first_client = client_weights_list[0]
    lora_a_keys = [k for k in first_client.keys() if "lora_A" in k]
    
    fv_dict = {}
    principal_subspaces: Dict[str, torch.Tensor] = {}

    base_delta_ws: Dict[str, torch.Tensor] = {}
    if base_weights is not None:
        for a_key in lora_a_keys:
            b_key = a_key.replace("lora_A", "lora_B")
            if a_key not in base_weights or b_key not in base_weights:
                continue
            A_base = base_weights[a_key].to(device).float()
            B_base = base_weights[b_key].to(device).float()
            if A_base.dim() != 2 or B_base.dim() != 2:
                continue
            base_delta_ws[a_key] = torch.matmul(B_base, A_base)
    
    for a_key in lora_a_keys:
        b_key = a_key.replace("lora_A", "lora_B")

        delta_Ws = []
        for client_weights in client_weights_list:
            if a_key not in client_weights or b_key not in client_weights:
                continue
            
            A = client_weights[a_key].to(device).float()
            B = client_weights[b_key].to(device).float()
            
            if A.dim() != 2 or B.dim() != 2:
                continue
            
            delta_w = torch.matmul(B, A)
            if base_delta_ws:
                base_delta = base_delta_ws.get(a_key)
                if base_delta is not None:
                    delta_w = delta_w - base_delta
            delta_Ws.append(delta_w)
        
        if len(delta_Ws) < 2:
            continue
        
        n_clients = len(delta_Ws)
        weights_np = np.ones(n_clients, dtype=np.float64) / n_clients
        
        Us = []
        inferred_rank = None
        
        for delta_W in delta_Ws:
            try:
                if use_lowrank or lowrank_q is not None:
                    min_dim = min(delta_W.shape[0], delta_W.shape[1])
                    if lowrank_q is not None:
                        q = min(int(lowrank_q), max(1, min_dim // 2))
                    else:
                        q = min(20, max(1, min_dim // 2))
                    
                    if min_dim > 10 and q < min_dim:
                        U, _, _ = torch.svd_lowrank(delta_W, q=q, niter=2)
                    else:
                        U, _, _ = torch.linalg.svd(delta_W, full_matrices=False)
                else:
                    U, _, _ = torch.linalg.svd(delta_W, full_matrices=False)
            except Exception as e:
                logger.error(f"SVD failed for layer {a_key}: {e}")
                continue
            
            if inferred_rank is None:
                if rank is None:
                    inferred_rank = min(U.shape[1], 10)
                else:
                    inferred_rank = min(int(rank), U.shape[1])
            
            U_r = U[:, :inferred_rank].cpu().numpy().astype(np.float32, copy=False)
            
            U_r, _ = np.linalg.qr(U_r)
            
            Us.append(U_r)
        
        if len(Us) < 2:
            continue
        
        r = inferred_rank
        d_out = Us[0].shape[0]
        
        try:
            M = np.concatenate(
                [np.sqrt(w_i).astype(np.float32) * U_i for U_i, w_i in zip(Us, weights_np)],
                axis=1
            )
        except Exception as e:
            logger.error(f"Concatenation failed for layer {a_key}: {e}")
            continue
        
        try:
            U_m, s, _ = np.linalg.svd(M, full_matrices=False)
            U_star = U_m[:, :r].astype(np.float32, copy=False)
            principal_subspaces[a_key] = torch.from_numpy(U_star).to(dtype=torch.float32, device="cpu")
        except Exception as e:
            logger.error(f"SVD of M failed for layer {a_key}: {e}")
            continue
        
        distances = np.empty((len(Us),), dtype=np.float64)
        for idx, U_i in enumerate(Us):
            proj = U_i.T @ U_star
            fro_sq = float(np.linalg.norm(proj, ord="fro") ** 2)
            d_i_sq = float(r - fro_sq)
            
            if d_i_sq < 0:
                d_i_sq = 0.0
            elif d_i_sq > r:
                d_i_sq = float(r)
            
            distances[idx] = d_i_sq
        
        FV = float(np.sum(weights_np * distances))
        fv_dict[a_key] = FV
    
    return fv_dict, principal_subspaces


def _load_client_states_for_aggregation(
    selected_clients_set,
    output_dir,
    epoch,
):
    client_list = list(selected_clients_set)
    client_states: List[Dict[str, torch.Tensor]] = []
    loaded_client_ids: List[int] = []

    for client_id in client_list:
        client_path = os.path.join(
            output_dir, str(epoch), f"local_output_{client_id}", "pytorch_model.bin"
        )
        if not os.path.exists(client_path):
            logger.warning("Missing client weights at %s, skipping.", client_path)
            continue
        client_states.append(torch.load(client_path, map_location="cpu", weights_only=True))
        loaded_client_ids.append(client_id)

    return client_states, loaded_client_ids


def _get_client_aggregation_weights(
    client_ids,
    local_dataset_len_dict,
    use_dataset_size_weighting: bool = False,
):
    if len(client_ids) == 0:
        return torch.empty(0, dtype=torch.float32)

    if use_dataset_size_weighting:
        weights = torch.tensor(
            [float(local_dataset_len_dict.get(client_id, 1.0)) for client_id in client_ids],
            dtype=torch.float32,
        )
        if torch.sum(weights).item() > 0:
            return normalize(weights, p=1, dim=0)

    return normalize(torch.ones(len(client_ids), dtype=torch.float32), p=1, dim=0)


def _build_subspace_projected_state(
    model,
    selected_clients_set,
    output_dir,
    local_dataset_len_dict,
    epoch,
    global_subspaces: Optional[Dict[str, torch.Tensor]] = None,
    layer_conflicts: Optional[Dict[str, float]] = None,
    layer_frechet_variance: Optional[Dict[str, float]] = None,
    eps: float = 1e-12,
    orth_distance_temperature: float = 1.0,
    use_dataset_size_weighting: bool = True,
):
    client_list = list(selected_clients_set)
    if len(client_list) == 0:
        return None

    global_state = {
        k: v.detach().cpu() for k, v in get_peft_model_state_dict(model, adapter_name="default").items()
    }

    client_states, loaded_client_ids = _load_client_states_for_aggregation(
        selected_clients_set,
        output_dir,
        epoch,
    )

    if len(client_states) == 0:
        logger.warning("[SubspaceProj] No client states loaded; skipping aggregation.")
        return None

    weight_tensor = _get_client_aggregation_weights(
        loaded_client_ids,
        local_dataset_len_dict or {},
        use_dataset_size_weighting=use_dataset_size_weighting,
    )

    print(
        f"[SubspaceProj][round {epoch}] loaded {len(client_states)}/{len(client_list)} clients "
        f"(weight_sum={float(weight_tensor.sum().item()):.4f}, "
        f"min={float(weight_tensor.min().item()):.4f}, max={float(weight_tensor.max().item()):.4f}, "
        f"dataset_weighting={use_dataset_size_weighting}, "
        f"orth_temp={float(orth_distance_temperature) if orth_distance_temperature is not None else float('nan'):.4f}, "
    )

    aggregated_state: Dict[str, torch.Tensor] = {}
    global_subspaces = global_subspaces or {}
    layer_conflicts = layer_conflicts or {}
    layer_fv = layer_frechet_variance or {}

    def _distance_to_mean_subspace(
        B_i: torch.Tensor,
        A_i: torch.Tensor,
        U_ref: Optional[torch.Tensor],
        eps: float = 1e-12,
        q: Optional[int] = None,
        niter: int = 2,
    ) -> float:
        if U_ref is None or U_ref.dim() != 2:
            return 0.0

        try:
            delta_w = B_i @ A_i
            if delta_w.dim() != 2:
                return 0.0

            d_out, d_in = delta_w.shape
            min_dim = min(d_out, d_in)

            r_ref = U_ref.shape[1]
            if r_ref <= 0:
                return 0.0

            if q is None:
                q_eff = min(min_dim, max(1, min(4 * r_ref, 64)))
            else:
                q_eff = int(q)
                q_eff = max(1, min(q_eff, min_dim))

            q_eff = max(q_eff, r_ref)

            if min_dim <= 10 or q_eff >= min_dim:
                U_i, _, _ = torch.linalg.svd(delta_w, full_matrices=False)
            else:
                U_i, _, _ = torch.svd_lowrank(delta_w, q=q_eff, niter=niter)

            r = min(r_ref, U_i.shape[1])
            if r <= 0:
                return 0.0

            U_i_r = U_i[:, :r]
            U_ref_r = U_ref[:, :r]

            U_i_r, _ = torch.linalg.qr(U_i_r, mode="reduced")
            U_ref_r, _ = torch.linalg.qr(U_ref_r, mode="reduced")

            C = U_i_r.T @ U_ref_r
            fro_sq = torch.linalg.norm(C, ord="fro")**2
            fro_sq = torch.clamp(fro_sq, 0.0, float(r))

            dist_sq = float(r) - float(fro_sq)
            dist_sq = max(0.0, min(dist_sq, float(r)))

            dist = dist_sq ** 0.5

            return dist

        except Exception as exc:
            logger.debug(f"[SubspaceProj] distance computation failed: {exc}")
            return 0.0


    def _robust_distance_weight(dist_value: float) -> float:
        if not math.isfinite(dist_value) or dist_value <= 0.0:
            return 0.0
        T = orth_distance_temperature if orth_distance_temperature is not None else 1.0
        T = max(float(T), eps)
        weight = 1.0 / (1.0 + dist_value / T)
        if weight < eps:
            return 0.0
        return min(1.0, weight)

    lora_a_keys = [k for k in global_state.keys() if "lora_A" in k]

    for a_key in lora_a_keys:
        b_key = a_key.replace("lora_A", "lora_B")
        if b_key not in global_state:
            continue

        conflict = float(layer_conflicts.get(a_key, 0.0))
        conflict = min(1.0, max(0.0, conflict))

        U = global_subspaces.get(a_key)
        if U is not None:
            U = U.to(dtype=torch.float32)

        fv_value = layer_fv.get(a_key)
        rank_info = U.shape[1] if (U is not None and U.dim() > 1) else None
        fv_str: str
        if fv_value is not None:
            try:
                fv_str = f"{float(fv_value):.6f}"
            except (TypeError, ValueError):
                fv_str = str(fv_value)
        else:
            fv_str = "None"
        print(
            f"[SubspaceProj][round {epoch}] layer={a_key} conflict={conflict:.4f} "
            f"subspace_rank={rank_info} FV={fv_str}"
        )

        A_sum = torch.zeros_like(global_state[a_key], dtype=torch.float32)
        B_proj_sum = torch.zeros_like(global_state[b_key], dtype=torch.float32)
        B_orth_components: List[torch.Tensor] = []
        orth_weights_raw: List[float] = []

        for state, w in zip(client_states, weight_tensor):
            if a_key not in state or b_key not in state:
                continue

            A_i = state[a_key].to(dtype=torch.float32)
            B_i = state[b_key].to(dtype=torch.float32)

            if U is not None and U.shape[0] == B_i.shape[0]:
                proj_part = torch.matmul(U, torch.matmul(U.T, B_i))
                orth_part = B_i - proj_part
                dist_weight = _distance_to_mean_subspace(B_i, A_i, U, eps=eps)
            else:
                proj_part = B_i
                orth_part = torch.zeros_like(B_i)
                dist_weight = 0.0

            weight = float(w.item()) if torch.is_tensor(w) else float(w)
            A_sum += weight * A_i
            B_proj_sum += weight * proj_part
            orth_weight = _robust_distance_weight(dist_weight)
            if orth_weight > eps:
                B_orth_components.append(orth_part)
                orth_weights_raw.append(weight * orth_weight)

        B_orth_sum = torch.zeros_like(global_state[b_key], dtype=torch.float32)
        if B_orth_components:
            orth_weight_tensor = torch.tensor(orth_weights_raw, dtype=torch.float32)
            weight_sum = torch.sum(orth_weight_tensor)
            if weight_sum > eps:
                orth_weight_tensor = orth_weight_tensor / (weight_sum + eps)
                for part, ow in zip(B_orth_components, orth_weight_tensor):
                    B_orth_sum += float(ow.item()) * part
        B_sum = B_proj_sum + B_orth_sum
        print(
            f"[SubspaceProj][round {epoch}] layer={a_key} clients={len(client_states)} "
            f"orth_used={len(orth_weights_raw)} "
            f"orth_weight_sum={float(sum(orth_weights_raw)) if orth_weights_raw else 0.0:.4f}"
        )

        A_out = A_sum.to(dtype=global_state[a_key].dtype, device=global_state[a_key].device)
        B_out = B_sum.to(dtype=global_state[b_key].dtype, device=global_state[b_key].device)

        aggregated_state[a_key] = A_out
        aggregated_state[b_key] = B_out

    for key, tensor in global_state.items():
        if key not in aggregated_state:
            aggregated_state[key] = tensor

    return aggregated_state


def ALIGNServer(
    model,
    selected_clients_set,
    output_dir,
    local_dataset_len_dict,
    epoch,
    global_subspaces: Optional[Dict[str, torch.Tensor]] = None,
    layer_conflicts: Optional[Dict[str, float]] = None,
    layer_frechet_variance: Optional[Dict[str, float]] = None,
    eps: float = 1e-12,
    orth_distance_temperature: float = 1.0,
):
    aggregated_state = _build_subspace_projected_state(
        model,
        selected_clients_set,
        output_dir,
        local_dataset_len_dict,
        epoch,
        global_subspaces=global_subspaces,
        layer_conflicts=layer_conflicts,
        layer_frechet_variance=layer_frechet_variance,
        eps=eps,
        orth_distance_temperature=orth_distance_temperature,
        use_dataset_size_weighting=True,
    )
    if aggregated_state is None:
        return model

    set_peft_model_state_dict(model, aggregated_state, "default")
    aggregated_layers = sum(1 for key in aggregated_state if "lora_A" in key)
    print(
        f"[SubspaceProj][round {epoch}] aggregation complete: "
        f"aggregated_layers={aggregated_layers}, total_params={len(aggregated_state)}"
    )
    return model


def FedAvg(model, selected_clients_set, output_dir, local_dataset_len_dict, epoch):
    weighted_single_weights = _aggregate_client_adapters(
        selected_clients_set,
        output_dir,
        local_dataset_len_dict,
        epoch,
        use_dataset_size_weighting=False,
    )
    if weighted_single_weights is None:
        return model

    set_peft_model_state_dict(model, weighted_single_weights, "default")

    return model


def _aggregate_client_adapters(
    selected_clients_set,
    output_dir,
    local_dataset_len_dict,
    epoch,
    use_dataset_size_weighting: bool = False,
):
    client_list = list(selected_clients_set)
    if len(client_list) == 0:
        return None

    weights_array = _get_client_aggregation_weights(
        client_list,
        local_dataset_len_dict or {},
        use_dataset_size_weighting=use_dataset_size_weighting,
    )

    aggregated_weights = None
    for idx, client_id in enumerate(client_list):
        single_output_dir = os.path.join(
            output_dir,
            str(epoch),
            f"local_output_{client_id}",
            "pytorch_model.bin",
        )
        single_weights = torch.load(single_output_dir, map_location="cpu", weights_only=True)
        if aggregated_weights is None:
            aggregated_weights = {
                key: single_weights[key].float() * weights_array[idx]
                for key in single_weights.keys()
            }
        else:
            aggregated_weights = {
                key: aggregated_weights[key] + single_weights[key].float() * weights_array[idx]
                for key in single_weights.keys()
            }

    return aggregated_weights