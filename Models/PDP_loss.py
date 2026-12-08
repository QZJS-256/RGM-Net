import torch
import torch.nn as nn
import torch.nn.functional as F


class PDP_Loss(nn.Module):
    """
    Top-K PDP regularization and export helper for cluster instance features.

    X:
        [N, D]
    """

    def __init__(
        self,
        in_dim,
        num_classes=3,
        pdp_steps=10,
        pdp_topk=64,
        head=None
    ):
        super().__init__()
        self.head = head if head is not None else nn.Linear(in_dim, num_classes)
        self.pdp_steps = pdp_steps
        self.pdp_topk = pdp_topk

    def forward_mean(self, X):
        return X.mean(dim=-2)

    def forward_head(self, x_mean):
        return self.head(x_mean)

    def compute_feature_alpha(self, X):
        if X.ndim != 2:
            raise ValueError(
                f"PDP_Loss expects [N, D], got {tuple(X.shape)}"
            )
        return X.var(dim=0, unbiased=False)

    def get_topk_indices(self, X):
        k = max(1, min(int(self.pdp_topk), X.shape[1]))
        return torch.topk(
            self.compute_feature_alpha(X),
            k=k,
            largest=True
        ).indices

    def compute_PDP(
        self,
        X,
        target_cls=None,
        mode="slope",
        top_idx=None,
        return_curves=False
    ):
        if X.ndim != 2:
            raise ValueError(
                f"PDP_Loss expects [N, D], got {tuple(X.shape)}"
            )

        _, D = X.shape
        base_logits = self.forward_head(
            self.forward_mean(X)
        )

        if target_cls is None:
            target_cls = base_logits.argmax(dim=-1)

        if torch.is_tensor(target_cls):
            target_cls = int(target_cls.detach().item())

        if top_idx is None:
            top_idx = self.get_topk_indices(X)

        pdp_coef = torch.zeros(
            D,
            device=X.device,
            dtype=X.dtype
        )

        curves = []

        for d_tensor in top_idx:
            d = int(d_tensor.item())
            feat_min = X[:, d].min()
            feat_max = X[:, d].max()

            if torch.abs(feat_max - feat_min) < 1e-6:
                if return_curves:
                    curves.append({
                        "feature_id": d,
                        "grid": [float(feat_min.detach().cpu())],
                        "response": [
                            float(base_logits[target_cls].detach().cpu())
                        ]
                    })
                continue

            grid_vals = torch.linspace(
                feat_min,
                feat_max,
                self.pdp_steps,
                device=X.device,
                dtype=X.dtype
            )

            preds = []
            for v in grid_vals:
                Xp = X.clone()
                Xp[:, d] = v
                logits = self.forward_head(
                    self.forward_mean(Xp)
                )
                preds.append(logits[target_cls])

            preds = torch.stack(preds)

            if mode == "range":
                pdp_coef[d] = preds.max() - preds.min()
            elif mode == "std":
                pdp_coef[d] = preds.std(unbiased=False)
            elif mode == "slope":
                pdp_coef[d] = torch.mean(
                    torch.abs(preds[1:] - preds[:-1])
                )
            else:
                raise ValueError(
                    f"Unknown PDP mode: {mode}"
                )

            if return_curves:
                curves.append({
                    "feature_id": d,
                    "grid": grid_vals.detach().cpu().tolist(),
                    "response": preds.detach().cpu().tolist()
                })

        if return_curves:
            return pdp_coef, curves

        return pdp_coef

    def compute_explain_loss(
        self,
        X,
        lambda_pdp=1.0,
        pdp_mode="slope",
        target_cls=None
    ):
        if X.ndim != 2:
            raise ValueError(
                f"PDP_Loss expects [N, D], got {tuple(X.shape)}"
            )

        if X.shape[0] < 2:
            return X.new_zeros(())

        top_idx = self.get_topk_indices(X)
        feature_scores = self.compute_feature_alpha(X)

        pdp_scores = self.compute_PDP(
            X,
            target_cls=target_cls,
            mode=pdp_mode,
            top_idx=top_idx
        )

        feature_alpha = F.softmax(
            feature_scores[top_idx],
            dim=0
        )

        pdp_alpha = F.softmax(
            pdp_scores[top_idx],
            dim=0
        )

        return lambda_pdp * F.mse_loss(
            feature_alpha,
            pdp_alpha
        )

    @torch.no_grad()
    def export_details(
        self,
        X,
        target_cls=None,
        pdp_mode="slope"
    ):
        """
        Return all PDP data needed by Results_codes without rerunning the
        feature extractor or reconstructing model internals.
        """
        if X.ndim != 2:
            raise ValueError(
                f"PDP_Loss expects [N, D], got {tuple(X.shape)}"
            )

        if X.shape[0] == 0:
            return {
                "target_cls": None,
                "top_idx": [],
                "feature_variance": [],
                "pdp_scores": [],
                "curves": []
            }

        top_idx = self.get_topk_indices(X)
        base_logits = self.forward_head(
            self.forward_mean(X)
        )

        if target_cls is None:
            target_cls = int(
                base_logits.argmax(dim=-1).item()
            )

        pdp_scores, curves = self.compute_PDP(
            X,
            target_cls=target_cls,
            mode=pdp_mode,
            top_idx=top_idx,
            return_curves=True
        )

        feature_scores = self.compute_feature_alpha(X)

        return {
            "target_cls": int(target_cls),
            "top_idx": top_idx.cpu().tolist(),
            "feature_variance": feature_scores[top_idx].cpu().tolist(),
            "pdp_scores": pdp_scores[top_idx].cpu().tolist(),
            "curves": curves
        }
