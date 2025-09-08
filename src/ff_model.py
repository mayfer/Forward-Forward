import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src import utils


class FF_model(torch.nn.Module):
    """The model trained with Forward-Forward (FF)."""

    def __init__(self, opt):
        super(FF_model, self).__init__()

        self.opt = opt
        self.num_channels = [self.opt.model.hidden_dim] * self.opt.model.num_layers
        self.act_fn = ReLU_full_grad()

        # Initialize the model.
        self.model = nn.ModuleList([nn.Linear(784, self.num_channels[0])])
        for i in range(1, len(self.num_channels)):
            self.model.append(nn.Linear(self.num_channels[i - 1], self.num_channels[i]))

        # Initialize forward-forward loss.
        self.ff_loss = nn.BCEWithLogitsLoss()

        # Initialize peer normalization loss.
        self.running_means = [
            torch.zeros(self.num_channels[i], device=getattr(self.opt, "device", "cpu")) + 0.5
            for i in range(self.opt.model.num_layers)
        ]

        # Initialize downstream classification loss.
        channels_for_classification_loss = sum(
            self.num_channels[-i] for i in range(self.opt.model.num_layers - 1)
        )
        self.linear_classifier = nn.Sequential(
            nn.Linear(channels_for_classification_loss, 10, bias=False)
        )
        self.classification_loss = nn.CrossEntropyLoss()

        # Harmonic goodness configuration (Phase 1).
        self.harm_cfg = getattr(self.opt.model, "harmonic", None)
        self.harmonic_enabled = bool(self.harm_cfg.enabled) if self.harm_cfg is not None else False
        self._epoch = 0  # updated each epoch by main.train()

        if self.harmonic_enabled:
            # Validate/prepare configuration.
            self.harm_layer_idx = int(self.harm_cfg.layer_idx)
            assert 0 <= self.harm_layer_idx < self.opt.model.num_layers, "harmonic.layer_idx out of range"
            n_units = self.num_channels[self.harm_layer_idx]

            # --- Precompute harmonic comb templates T[f0, i] ---
            # f0 candidates placed with a safe margin so k*f0 stays in-bounds for most k.
            margin = max(2, int(math.ceil(math.log2(max(2, int(self.harm_cfg.K)))))) + 1
            f0_pos = torch.linspace(
                margin, max(margin, n_units - 1 - margin), steps=int(self.harm_cfg.num_f0_bins)
            )
            T = self._build_comb_templates(
                n_units=n_units,
                f0_positions=f0_pos,
                K=int(self.harm_cfg.K),
                sigma_bins=float(self.harm_cfg.sigma_bins),
            )
            self.register_buffer("harm_f0_positions", f0_pos)
            self.register_buffer("harm_comb_templates", T)  # [num_f0, n_units]

            # --- Precompute roughness (consonance-based) matrix on octave classes ---
            P = int(self.harm_cfg.coarse_bins)
            interval_mus = torch.tensor(self.harm_cfg.consonant_intervals, dtype=torch.float32)
            interval_wts = torch.tensor(self.harm_cfg.interval_weights, dtype=torch.float32)
            assert interval_mus.numel() == interval_wts.numel(), "interval weights must match intervals"
            D = self._build_roughness_matrix(
                coarse_bins=P,
                interval_mus=interval_mus,
                interval_wts=interval_wts,
                sigma=float(self.harm_cfg.interval_sigma),
            )
            self.harm_coarse_bins = P
            self.register_buffer("harm_roughness_D", D)  # [P, P]

        # Initialize weights.
        self._init_weights()

    # Expose epoch (for warmup/ramp scheduling).
    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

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

    def _layer_norm(self, z, eps=1e-8):
        return z / (torch.sqrt(torch.mean(z ** 2, dim=-1, keepdim=True)) + eps)

    def _calc_peer_normalization_loss(self, idx, z):
        # Only calculate mean activity over positive samples.
        mean_activity = torch.mean(z[:self.opt.input.batch_size], dim=0)

        self.running_means[idx] = self.running_means[
            idx
        ].detach() * self.opt.model.momentum + mean_activity * (
            1 - self.opt.model.momentum
        )

        peer_loss = (torch.mean(self.running_means[idx]) - self.running_means[idx]) ** 2
        return torch.mean(peer_loss)

    def _calc_ff_loss(self, z, labels):
        sum_of_squares = torch.sum(z ** 2, dim=-1)
        logits = sum_of_squares - z.shape[1]
        ff_loss = self.ff_loss(logits, labels.float())
        with torch.no_grad():
            ff_accuracy = (
                torch.sum((torch.sigmoid(logits) > 0.5) == labels)
                / z.shape[0]
            ).item()
        return ff_loss, ff_accuracy

    # ---------- Harmonicity + Roughness (Phase 1) ----------
    @staticmethod
    def _build_comb_templates(n_units, f0_positions, K, sigma_bins):
        """
        Build soft harmonic comb templates T[f0, i] where bins i=0..n_units-1 approximate log2-frequency indices.
        For a given f0 position (in bin units), target harmonic peaks are at i ≈ f0 + log2(k), k=1..K, with Gaussian blur.
        """
        device = f0_positions.device
        i_axis = torch.arange(n_units, device=device, dtype=torch.float32)  # [n_units]
        log2_k = torch.tensor([math.log2(k) for k in range(1, K + 1)], device=device)  # [K]

        centers = f0_positions[:, None] + log2_k[None, :]  # [num_f0, K]
        d = i_axis[None, None, :] - centers[:, :, None]    # [num_f0, K, n_units]
        T = torch.exp(-0.5 * (d / sigma_bins) ** 2).sum(dim=1)  # [num_f0, n_units]
        # Normalize each template to unit sum to keep scale modest.
        T = T / (T.sum(dim=1, keepdim=True) + 1e-8)
        return T

    @staticmethod
    def _wrapped_delta_matrix(P):
        """
        Compute wrapped fractional distances in log2-units for octave classes on P bins.
        Returns d[a,b] in [0, 0.5], i.e., min(|a-b|/P, 1 - |a-b|/P).
        """
        idx = torch.arange(P, dtype=torch.float32)
        diff = (idx[None, :] - idx[:, None]).abs()  # [P, P]
        d = diff / float(P)
        d = torch.minimum(d, 1.0 - d)
        return d

    @classmethod
    def _build_roughness_matrix(cls, coarse_bins, interval_mus, interval_wts, sigma):
        """
        Build consonance-informed roughness matrix D[P,P] ≈ 1 - C(d),
        where C(d) is a mixture of Gaussians peaked at consonant intervals (wrapped to the octave).
        """
        d = cls._wrapped_delta_matrix(coarse_bins)  # [P,P], in [0,0.5]
        mu = interval_mus[:, None, None]  # [R,1,1]
        wt = interval_wts[:, None, None]  # [R,1,1]
        C = torch.exp(-0.5 * ((d[None, :, :] - mu) / sigma) ** 2)  # [R,P,P]
        C = (wt * C).sum(dim=0)  # [P,P]
        C = C / (C.max() + 1e-8)  # normalize
        D = 1.0 - C
        D.fill_diagonal_(0.0)
        D = torch.clamp(D, min=0.0)
        return D

    def _effective_lambda(self):
        """Warmup (λ=0) and ramp λ linearly up to target roughness_weight."""
        if not self.harmonic_enabled:
            return 0.0
        w = float(self.harm_cfg.roughness_weight)
        warm = int(self.harm_cfg.warmup_epochs)
        ramp = int(self.harm_cfg.ramp_epochs)
        e = self._epoch
        if e < warm:
            return 0.0
        if ramp <= 0:
            return w
        t = min(1.0, max(0.0, (e - warm) / ramp))
        return w * t

    def _calc_harmonic_ff_loss(self, z, labels):
        """
        BCE-with-logits on a composite score:
          score = E_{p(f0)}[ comb_response(f0) ]  -  λ_eff * Roughness,
        with:
          comb_response normalized by total activation (scale-free),
          Roughness normalized by energy (scale-free),
          optional centering of logits, and small auxiliary energy-BCE to prevent collapse.
        """
        assert self.harmonic_enabled, "Harmonic loss called but not enabled."

        # Nonnegative amplitudes from post-activation (ReLU forward).
        a = z  # [B, n_units] (>=0)

        # --- Comb response (scale-free) ---
        # Raw response r = a @ T^T ; optionally normalize by total activation.
        r_raw = torch.matmul(a, self.harm_comb_templates.t())  # [B, num_f0]
        if bool(self.harm_cfg.comb_normalize):
            denom = a.sum(dim=1, keepdim=True) + 1e-8
            r = r_raw / denom
        else:
            r = r_raw

        alpha = float(self.harm_cfg.alpha_softmax)
        p = torch.softmax(alpha * r, dim=1)                # [B, num_f0]
        G_harm = torch.sum(p * r, dim=1)                   # [B]

        # --- Roughness (scale-free) on octave-classes ---
        P = self.harm_coarse_bins
        B, N = a.shape
        remainder = (P - (N % P)) % P
        a_pad = F.pad(a, (0, remainder), mode="constant", value=0.0) if remainder else a
        G = a_pad.shape[1] // P
        a_coarse = a_pad.view(B, G, P).sum(dim=1)          # [B, P]

        Dy = torch.matmul(a_coarse, self.harm_roughness_D) # [B, P]
        rough_raw = torch.sum(a_coarse * Dy, dim=1)        # [B]
        if bool(self.harm_cfg.roughness_normalize):
            energy = torch.sum(a_coarse * a_coarse, dim=1) + 1e-8
            Rough = rough_raw / energy
        else:
            Rough = rough_raw

        lam_eff = self._effective_lambda()
        score = G_harm - lam_eff * Rough                   # [B]

        # Centering (helps avoid "both sides hover at 0" traps).
        if bool(self.harm_cfg.center_logits):
            score = score - score.mean()

        beta = float(self.harm_cfg.beta)
        theta = float(self.harm_cfg.theta)
        logits = beta * (score - theta)                    # [B]

        # Primary harmonic BCE
        ff_harm = self.ff_loss(logits, labels.float())

        # Auxiliary vanilla energy-based BCE on THIS layer (prevents dead activations)
        aux_w = float(self.harm_cfg.aux_energy_bce_weight)
        if aux_w > 0.0:
            ss = torch.sum(z ** 2, dim=-1)
            logits_energy = ss - z.shape[1]
            ff_aux = self.ff_loss(logits_energy, labels.float())
            ff_total = ff_harm + aux_w * ff_aux
        else:
            ff_total = ff_harm

        with torch.no_grad():
            ff_accuracy = (
                torch.sum((torch.sigmoid(logits) > 0.5) == labels) / z.shape[0]
            ).item()

        # Log scalars (means over batch)
        harm_mean = G_harm.mean()
        rough_mean = Rough.mean()
        return ff_total, ff_accuracy, harm_mean, rough_mean, lam_eff

    # ---------- /Harmonicity block ----------

    def forward(self, inputs, labels):
        device = getattr(self.opt, "device", "cpu")
        scalar_outputs = {
            "Loss": torch.zeros(1, device=device),
            "Peer Normalization": torch.zeros(1, device=device),
        }

        # Concatenate positive and negative samples and create corresponding labels.
        z = torch.cat([inputs["pos_images"], inputs["neg_images"]], dim=0)
        posneg_labels = torch.zeros(z.shape[0], device=device)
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

            if self.harmonic_enabled and idx == self.harm_layer_idx:
                ff_loss, ff_accuracy, harm_mean, rough_mean, lam_eff = self._calc_harmonic_ff_loss(z, posneg_labels)
                scalar_outputs[f"loss_layer_{idx}"] = ff_loss
                scalar_outputs[f"ff_accuracy_layer_{idx}"] = ff_accuracy
                scalar_outputs[f"harmonicity_score_layer_{idx}"] = harm_mean
                scalar_outputs[f"roughness_score_layer_{idx}"] = rough_mean
                scalar_outputs[f"roughness_lambda_eff_layer_{idx}"] = torch.tensor(lam_eff, device=z.device)
                scalar_outputs["Loss"] += ff_loss
            else:
                ff_loss, ff_accuracy = self._calc_ff_loss(z, posneg_labels)
                scalar_outputs[f"loss_layer_{idx}"] = ff_loss
                scalar_outputs[f"ff_accuracy_layer_{idx}"] = ff_accuracy
                scalar_outputs["Loss"] += ff_loss

            # Stop gradients across layers (local-only learning).
            z = z.detach()

            # Per-layer normalization before next layer.
            z = self._layer_norm(z)

        scalar_outputs = self.forward_downstream_classification_model(
            inputs, labels, scalar_outputs=scalar_outputs
        )

        return scalar_outputs

    def forward_downstream_classification_model(
        self, inputs, labels, scalar_outputs=None,
    ):
        device = getattr(self.opt, "device", "cpu")
        if scalar_outputs is None:
            scalar_outputs = {
                "Loss": torch.zeros(1, device=device),
            }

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