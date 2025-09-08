import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src import utils


def _log2(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x) / math.log(2.0)


class FF_model(torch.nn.Module):
    """The model trained with Forward-Forward (FF) using a harmonicity-based local loss."""

    def __init__(self, opt):
        super(FF_model, self).__init__()

        self.opt = opt
        self.num_channels = [self.opt.model.hidden_dim] * self.opt.model.num_layers
        self.act_fn = ReLU_full_grad()

        # Initialize the model.
        self.model = nn.ModuleList([nn.Linear(784, self.num_channels[0])])
        for i in range(1, len(self.num_channels)):
            self.model.append(nn.Linear(self.num_channels[i - 1], self.num_channels[i]))

        # Peer normalization (unchanged).
        self.running_means = [
            torch.zeros(self.num_channels[i], device=self.opt.device) + 0.5
            for i in range(self.opt.model.num_layers)
        ]

        # Downstream classifier (unchanged).
        channels_for_classification_loss = sum(
            self.num_channels[-i] for i in range(self.opt.model.num_layers - 1)
        )
        self.linear_classifier = nn.Sequential(
            nn.Linear(channels_for_classification_loss, 10, bias=False)
        )
        self.classification_loss = nn.CrossEntropyLoss()

        # ---- Harmonic goodness components ----
        hcfg = self.opt.model.harmonic
        self.h_fmin = float(hcfg.f_min_hz)
        self.h_fmax = float(hcfg.f_max_hz)
        self.h_num_f0 = int(hcfg.num_f0)
        self.h_K = int(hcfg.harmonics_K)
        self.h_sigma_cents = float(hcfg.comb_sigma_cents)
        self.h_max_lag_oct = float(hcfg.max_lag_octaves)
        self.h_consonant_ratios = [float(x) for x in hcfg.consonant_ratios]
        self.h_consonance_sigma_cents = float(hcfg.consonance_sigma_cents)
        self.h_lambda_base = float(hcfg.roughness_weight)
        self.h_beta = float(hcfg.beta)
        self.h_theta = float(hcfg.theta)

        # Annealing schedule
        self.anneal_enable = False
        self.anneal_start = 0
        self.anneal_end = 0
        self.anneal_max = self.h_lambda_base
        self.anneal_mode = "linear"
        try:
            ra = hcfg.roughness_anneal
            if ra is not None and bool(ra.enable):
                self.anneal_enable = True
                self.anneal_start = int(ra.start_epoch)
                self.anneal_end = int(ra.end_epoch)
                self.anneal_max = float(ra.max_weight)
                self.anneal_mode = str(getattr(ra, "schedule", "linear"))
        except Exception:
            pass
        self.current_epoch = 0  # will be set each epoch by main.py

        # Precompute per-layer frequency grids and templates
        self.log2_fmin = math.log2(self.h_fmin)
        self.log2_fmax = math.log2(self.h_fmax)

        # Per-layer comb templates and f0 heads
        self.comb_templates: List[torch.Tensor] = []
        self.lag_weights: List[torch.Tensor] = []
        self.lag_M: List[int] = []
        self.f0_heads = nn.ModuleList()

        for i, width in enumerate(self.num_channels):
            # Log-frequency grid metadata
            step_log2 = (self.log2_fmax - self.log2_fmin) / (width - 1)

            # Comb templates T (num_f0, width)
            T = self._build_comb_templates(
                step_log2=step_log2,
                width=width,
                num_f0=self.h_num_f0,
                K=self.h_K,
                sigma_cents=self.h_sigma_cents,
            ).to(self.opt.device)
            self.comb_templates.append(T)

            # Roughness (dissonance) lag weights W[m], m=1..M
            W, M = self._build_roughness_lag_weights(
                step_log2=step_log2,
                max_lag_oct=self.h_max_lag_oct,
                consonant_ratios=self.h_consonant_ratios,
                sigma_cents=self.h_consonance_sigma_cents,
            )
            self.lag_weights.append(W.to(self.opt.device))
            self.lag_M.append(M)

            # f0 prediction head (produces logits over num_f0)
            self.f0_heads.append(nn.Linear(width, self.h_num_f0, bias=True))

        self.ff_bce = nn.BCEWithLogitsLoss()
        self._init_weights()

    def set_epoch(self, epoch: int):
        """Called by the training loop to update the current epoch (for λ-annealing)."""
        self.current_epoch = int(epoch)

    def _current_lambda(self) -> float:
        """Compute λ for the current epoch based on the annealing schedule."""
        lam = self.h_lambda_base
        if not self.anneal_enable:
            return lam
        e = self.current_epoch
        if e < self.anneal_start:
            return 0.0
        if e >= self.anneal_end:
            return self.anneal_max
        # interpolate between 0 and max
        t = float(e - self.anneal_start) / max(1.0, float(self.anneal_end - self.anneal_start))
        if self.anneal_mode.lower() == "exp":
            k = 3.0  # growth steepness
            return self.anneal_max * (math.exp(k * t) - 1.0) / (math.exp(k) - 1.0)
        # default linear
        return self.anneal_max * t

    def _init_weights(self):
        for m in self.model.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(
                    m.weight, mean=0, std=1 / math.sqrt(m.weight.shape[0])
                )
                torch.nn.init.zeros_(m.bias)

        for m in self.linear_classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)

        for head in self.f0_heads:
            nn.init.normal_(head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(head.bias)

    # --------------------- Harmonic utilities ---------------------

    def _build_comb_templates(
        self, step_log2: float, width: int, num_f0: int, K: int, sigma_cents: float
    ) -> torch.Tensor:
        """
        Returns T of shape (num_f0, width) where each row is a soft harmonic comb
        centered on a candidate f0 value; soft peaks are Gaussians in index-space.
        """
        log2_f0s = torch.linspace(self.log2_fmin, self.log2_fmax, steps=num_f0)
        sigma_log2 = sigma_cents / 1200.0
        sigma_idx = sigma_log2 / step_log2
        log2_k = torch.log2(torch.arange(1, K + 1, dtype=torch.float32))

        idxs = torch.arange(width, dtype=torch.float32)
        T = []
        for lf0 in log2_f0s:
            idx0 = (lf0 - self.log2_fmin) / step_log2
            centers = idx0 + (log2_k / step_log2)
            gauss = torch.exp(-0.5 * ((idxs[None, :] - centers[:, None]) / sigma_idx) ** 2)
            T.append(gauss.sum(dim=0))
        T = torch.stack(T, dim=0)  # (num_f0, width)
        T = T / (T.amax(dim=1, keepdim=True) + 1e-8)
        return T

    def _build_roughness_lag_weights(
        self, step_log2: float, max_lag_oct: float,
        consonant_ratios: List[float], sigma_cents: float
    ):
        """
        Returns W (shape (M,)) where W[m-1] is the roughness penalty at lag m (m=1..M).
        Built as W = 1 - C_norm(delta), where C is a 'consonance' kernel peaking
        at small-integer-ratio log-intervals.
        """
        M = int(min(4096, max(1, math.floor(max_lag_oct / step_log2))))
        mu_log2 = torch.tensor([math.log2(r) for r in consonant_ratios], dtype=torch.float32)
        sigma_log2 = sigma_cents / 1200.0

        m = torch.arange(1, M + 1, dtype=torch.float32)
        delta = m * step_log2  # (M,)

        C = torch.zeros_like(delta)
        for mu in mu_log2:
            C = C + torch.exp(-0.5 * ((delta - mu) / sigma_log2) ** 2)

        C_norm = C / (C.max() + 1e-8)
        W = 1.0 - C_norm  # high when dissonant, low near consonant intervals
        # gentle decay with lag
        taper = torch.exp(-delta / max(1e-6, max_lag_oct))
        W = W * taper
        return W, M

    def _layer_norm(self, z, eps=1e-8):
        return z / (torch.sqrt(torch.mean(z ** 2, dim=-1, keepdim=True)) + eps)

    def _calc_peer_normalization_loss(self, idx, z):
        # Only calculate mean activity over positive samples.
        mean_activity = torch.mean(z[: self.opt.input.batch_size], dim=0)
        self.running_means[idx] = self.running_means[
            idx
        ].detach() * self.opt.model.momentum + mean_activity * (
            1 - self.opt.model.momentum
        )
        peer_loss = (torch.mean(self.running_means[idx]) - self.running_means[idx]) ** 2
        return torch.mean(peer_loss)

    def _acf_lags(self, a: torch.Tensor, M: int) -> torch.Tensor:
        """
        Autocorrelation-like values at lags 1..M for each sample.
        a: (B, N), nonnegative amplitudes
        returns: (B, M)
        """
        B, N = a.shape
        M = min(M, N - 1)
        if M <= 0:
            return torch.zeros(B, 0, device=a.device, dtype=a.dtype)
        vals = []
        for m in range(1, M + 1):
            v = (a[:, :-m] * a[:, m:]).sum(dim=1)  # (B,)
            vals.append(v)
        return torch.stack(vals, dim=1)  # (B, M)

    def _harmonic_goodness(self, idx: int, z: torch.Tensor, lam: float):
        """
        Compute G_harm per sample for layer idx with amplitude-aware normalization.

        We compute:
          E = sum_i a_i
          comb_norm = <a, T_f0> / E     (per f0), then take E_{p(f0)}[comb_norm]
          rough_norm = (sum_lag ACF[lag] * W[lag]) / (E^2)

          G = E * ( comb_norm_expectation - lam * rough_norm )

        This way, overall amplitude E scales the final goodness (salient loud harmonic states are rewarded),
        while structure is compared in normalized form to avoid scale blow-ups.
        """
        a = z  # post-activation amplitudes (>=0)
        B, width = a.shape
        eps = 1e-6

        # Energy proxy
        E = a.sum(dim=1)  # (B,)

        # Comb term (normalized by E)
        T = self.comb_templates[idx]  # (F, width)
        comb_raw = a @ T.t()  # (B, F)
        comb_norm = comb_raw / (E.unsqueeze(1) + eps)  # (B, F)

        # f0 distribution from a small local head
        logits_f0 = self.f0_heads[idx](a)  # (B, F)
        p_f0 = F.softmax(logits_f0, dim=1)
        comb_expect = (comb_norm * p_f0).sum(dim=1)  # (B,)

        # Roughness (normalized by E^2)
        W = self.lag_weights[idx]  # (M,)
        acf = self._acf_lags(a, M=self.lag_M[idx])  # (B, M)
        if acf.numel() == 0:
            rough_norm = torch.zeros(B, device=a.device, dtype=a.dtype)
        else:
            rough_raw = (acf * W.unsqueeze(0)).sum(dim=1)  # (B,)
            rough_norm = rough_raw / (E * E + eps)  # (B,)

        # Final goodness with amplitude scaling
        G = E * (comb_expect - float(lam) * rough_norm)  # (B,)

        # Diagnostics
        entropy = -(p_f0 * (p_f0 + 1e-8).log()).sum(dim=1).mean()  # scalar
        mean_comb = comb_expect.mean()   # scalar
        mean_rough = rough_norm.mean()   # scalar
        mean_energy = E.mean()           # scalar
        return G, mean_comb, mean_rough, entropy, mean_energy

    def _calc_ff_loss(self, idx: int, z: torch.Tensor, labels: torch.Tensor):
        lam = self._current_lambda()
        G, mean_comb, mean_rough, entropy, mean_energy = self._harmonic_goodness(idx, z, lam)
        logits = self.h_beta * (G - self.h_theta)
        ff_loss = self.ff_bce(logits, labels.float())
        with torch.no_grad():
            ff_accuracy = (
                ((torch.sigmoid(logits) > 0.5) == labels).sum() / z.shape[0]
            ).item()
        return (
            ff_loss,
            ff_accuracy,
            float(lam),
            mean_comb.item(),
            mean_rough.item(),
            entropy.item(),
            mean_energy.item(),
        )

    # --------------------- Forward passes ---------------------

    def forward(self, inputs, labels):
        scalar_outputs = {
            "Loss": torch.zeros(1, device=self.opt.device),
            "Peer Normalization": torch.zeros(1, device=self.opt.device),
        }

        # Concatenate positive and negative samples and create corresponding labels.
        z = torch.cat([inputs["pos_images"], inputs["neg_images"]], dim=0)
        posneg_labels = torch.zeros(z.shape[0], device=self.opt.device)
        posneg_labels[: self.opt.input.batch_size] = 1

        z = z.reshape(z.shape[0], -1)
        z = self._layer_norm(z)

        for idx, layer in enumerate(self.model):
            z = layer(z)
            z = self.act_fn.apply(z)

            if self.opt.model.peer_normalization > 0:
                peer_loss = self._calc_peer_normalization_loss(idx, z)
                scalar_outputs["Peer Normalization"] += peer_loss
                scalar_outputs["Loss"] += self.opt.model.peer_normalization * peer_loss

            (
                ff_loss,
                ff_accuracy,
                lam_val,
                mean_comb,
                mean_rough,
                entropy,
                mean_energy,
            ) = self._calc_ff_loss(idx, z, posneg_labels)

            scalar_outputs[f"loss_layer_{idx}"] = ff_loss
            scalar_outputs[f"ff_accuracy_layer_{idx}"] = ff_accuracy
            scalar_outputs[f"comb_layer_{idx}"] = mean_comb
            scalar_outputs[f"rough_layer_{idx}"] = mean_rough
            scalar_outputs[f"entropy_layer_{idx}"] = entropy
            scalar_outputs[f"energy_layer_{idx}"] = mean_energy
            scalar_outputs["rough_lambda"] = lam_val
            scalar_outputs["Loss"] += ff_loss

            # Stop gradients to earlier layers (local-only learning)
            z = z.detach()
            z = self._layer_norm(z)

        scalar_outputs = self.forward_downstream_classification_model(
            inputs, labels, scalar_outputs=scalar_outputs
        )

        return scalar_outputs

    def forward_downstream_classification_model(
        self, inputs, labels, scalar_outputs=None,
    ):
        if scalar_outputs is None:
            scalar_outputs = {"Loss": torch.zeros(1, device=self.opt.device)}

        z = inputs["neutral_sample"]
        z = z.reshape(z.shape[0], -1)
        z = self._layer_norm(z)

        input_classification_model = []

        with torch.no_grad():
            for idx, layer in enumerate(self.model):
                z = layer(z)
                z = self.act_fn.apply(z)
                z = self._layer_norm(z)

                if idx >= 1:
                    input_classification_model.append(z)

        input_classification_model = torch.concat(input_classification_model, dim=-1)

        output = self.linear_classifier(input_classification_model.detach())
        output = output - torch.max(output, dim=-1, keepdim=True)[0]
        classification_loss = self.classification_loss(output, labels["class_labels"])
        classification_accuracy = utils.get_accuracy(
            self.opt, output.data, labels["class_labels"]
        )

        scalar_outputs["Loss"] += classification_loss
        scalar_outputs["classification_loss"] = classification_loss
        scalar_outputs["classification_accuracy"] = classification_accuracy
        return scalar_outputs


class ReLU_full_grad(torch.autograd.Function):
    """ ReLU activation function that passes through the gradient irrespective of its input value. """

    @staticmethod
    def forward(ctx, input):
        return input.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone()