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

        # Harmonic goodness configuration.
        self.harm_cfg = getattr(self.opt.model, "harmonic", None)
        self.harmonic_enabled = bool(self.harm_cfg.enabled) if self.harm_cfg is not None else False
        self._epoch = 0  # updated each epoch by main.train()

        if self.harmonic_enabled:
            # Target layer for harmonic objective.
            self.harm_layer_idx = int(self.harm_cfg.layer_idx)
            assert 0 <= self.harm_layer_idx < self.opt.model.num_layers, "harmonic.layer_idx out of range"
            n_units = self.num_channels[self.harm_layer_idx]

            # ---- OPTIONAL learned harmonic axis (backward-compatible defaults) ----
            proj_cfg = getattr(self.harm_cfg, "project", None)
            self.harm_project_enabled = bool(getattr(proj_cfg, "enabled", False)) if proj_cfg is not None else False

            # Axis size used by harmonic losses (comb & roughness).
            self.harm_axis_bins = int(getattr(proj_cfg, "axis_bins", n_units)) if self.harm_project_enabled else n_units

            # Default values even if project is disabled (avoid AttributeError)
            self.harm_sigma_proj = float(getattr(proj_cfg, "sigma_proj_bins", 1.0)) if self.harm_project_enabled else 1.0
            self.harm_coord_uniform_weight = float(getattr(proj_cfg, "coord_uniform_weight", 0.0)) if self.harm_project_enabled else 0.0
            self.harm_smoothness_weight = float(getattr(proj_cfg, "smoothness_weight", 0.0)) if self.harm_project_enabled else 0.0
            self.harm_monotonic = bool(getattr(proj_cfg, "monotonic", False)) if self.harm_project_enabled else False

            # If project is enabled: learn monotonic unit coordinates via positive deltas + cumsum.
            if self.harm_project_enabled:
                init_delta = torch.full((n_units,), 0.01, dtype=torch.float32)
                self.harm_pos_delta = nn.Parameter(init_delta)

            # Comb templates on the (possibly learned) axis.
            margin = max(2, int(math.ceil(math.log2(max(2, int(self.harm_cfg.K)))))) + 1
            f0_pos = torch.linspace(
                margin, max(margin, self.harm_axis_bins - 1 - margin), steps=int(self.harm_cfg.num_f0_bins)
            )
            T = self._build_comb_templates(
                n_axis=self.harm_axis_bins,
                f0_positions=f0_pos,
                K=int(self.harm_cfg.K),
                sigma_bins=float(self.harm_cfg.sigma_bins),
            )
            self.register_buffer("harm_f0_positions", f0_pos)
            self.register_buffer("harm_comb_templates", T)  # [num_f0, axis_bins]

            # Roughness matrix on octave classes.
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

            # Extra alignment terms (defaults safe if project disabled).
            self.harm_alpha_frac = float(getattr(proj_cfg, "alpha_frac", 10.0)) if proj_cfg is not None else 10.0
            self.harm_comb_fraction_weight = float(getattr(proj_cfg, "comb_fraction_weight", 0.0)) if proj_cfg is not None else 0.0
            self.harm_entropy_weight = float(getattr(proj_cfg, "entropy_weight", 0.0)) if proj_cfg is not None else 0.0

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

    # ---------- Harmonic axis + Harmonicity/Roughness ----------

    @staticmethod
    def _build_comb_templates(n_axis, f0_positions, K, sigma_bins):
        """
        Build soft harmonic comb templates T[f0, f] on the axis f=0..n_axis-1 (log2-frequency-like indices).
        For a given f0 position (in axis-bin units), target harmonic peaks at f ≈ f0 + log2(k), k=1..K, with Gaussian blur.
        """
        device = f0_positions.device
        f_axis = torch.arange(n_axis, device=device, dtype=torch.float32)  # [n_axis]
        log2_k = torch.tensor([math.log2(k) for k in range(1, K + 1)], device=device)  # [K]

        centers = f0_positions[:, None] + log2_k[None, :]  # [num_f0, K]
        d = f_axis[None, None, :] - centers[:, :, None]    # [num_f0, K, n_axis]
        T = torch.exp(-0.5 * (d / sigma_bins) ** 2).sum(dim=1)  # [num_f0, n_axis]
        T = T / (T.sum(dim=1, keepdim=True) + 1e-8)  # normalized templates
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

    # --- Learned harmonic axis helpers ---

    def _harm_positions(self, device):
        """
        Return monotonic coordinates u[i] in [0, harm_axis_bins-1] for units at the harmonic layer.
        If learned-axis is disabled, return a linear identity grid matching unit indices.
        """
        n_units = self.num_channels[self.harm_layer_idx]
        axis_bins = self.harm_axis_bins
        if not self.harm_project_enabled:
            return torch.linspace(0, axis_bins - 1, steps=n_units, device=device)
        # learned monotonic coordinates via positive deltas + cumsum
        delta = F.softplus(self.harm_pos_delta) + 1e-6  # strictly positive
        cum = torch.cumsum(delta, dim=0)  # increasing
        u = (cum - cum.min()) / (cum.max() - cum.min() + 1e-8) * (axis_bins - 1)
        return u.to(device)

    def _project_to_axis(self, a, u):
        """
        Project unit amplitudes 'a' [B, N] onto axis bins [B, F] using Gaussian bumps centered at u[i].
        If learned-axis is disabled, this reduces to a smooth identity-ish histogram (sigma=1).
        """
        B, N = a.shape
        Fbins = self.harm_axis_bins
        device = a.device
        f_axis = torch.arange(Fbins, device=device, dtype=torch.float32)  # [F]
        sigma = self.harm_sigma_proj  # always defined (default 1.0)
        d = f_axis[None, :] - u[:, None]  # [N, F]
        K = torch.exp(-0.5 * (d / sigma) ** 2)  # [N, F]
        a_proj = torch.matmul(a, K)  # [B, F]
        return a_proj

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
        BCE-with-logits on a composite score over the projected harmonic axis.
        All attributes have safe defaults so this works even if 'project' is absent.
        """
        assert self.harmonic_enabled, "Harmonic loss called but not enabled."

        device = z.device
        a_units = z  # [B, N] >= 0

        # --- Project to harmonic axis ---
        u = self._harm_positions(device)               # [N]
        a_proj = self._project_to_axis(a_units, u)     # [B, F]
        energy_proj = a_proj.sum(dim=1, keepdim=True) + 1e-8  # [B,1]

        # --- Comb response on axis ---
        r_raw = torch.matmul(a_proj, self.harm_comb_templates.t())  # [B, num_f0]
        if bool(self.harm_cfg.comb_normalize):
            r = r_raw / energy_proj
        else:
            r = r_raw

        alpha = float(self.harm_cfg.alpha_softmax)
        p = torch.softmax(alpha * r, dim=1)              # [B, num_f0]
        G_harm = torch.sum(p * r, dim=1)                 # [B]

        # Comb fraction / entropy (safe defaults if weights 0)
        if self.harm_comb_fraction_weight > 0.0:
            p_frac = torch.softmax(self.harm_alpha_frac * r, dim=1)
            comb_frac = torch.sum(p_frac * (r_raw / energy_proj), dim=1)  # [B]
        else:
            comb_frac = torch.zeros_like(G_harm)

        if self.harm_entropy_weight > 0.0:
            p_safe = torch.clamp(p, min=1e-8)
            H = -torch.sum(p_safe * torch.log(p_safe), dim=1)             # [B]
        else:
            H = torch.zeros_like(G_harm)

        # --- Roughness / dissonance penalty on octave-classes ---
        P = self.harm_coarse_bins
        B, Fbins = a_proj.shape
        remainder = (P - (Fbins % P)) % P
        a_pad = F.pad(a_proj, (0, remainder), mode="constant", value=0.0) if remainder else a_proj
        Gp = a_pad.shape[1] // P
        a_coarse = a_pad.view(B, Gp, P).sum(dim=1)      # [B, P]
        Dy = torch.matmul(a_coarse, self.harm_roughness_D)  # [B, P]
        rough_raw = torch.sum(a_coarse * Dy, dim=1)     # [B]
        if bool(self.harm_cfg.roughness_normalize):
            e2 = torch.sum(a_coarse * a_coarse, dim=1) + 1e-8
            Rough = rough_raw / e2
        else:
            Rough = rough_raw

        # --- Local smoothness on the axis (only if weight > 0) ---
        if self.harm_smoothness_weight > 0.0:
            dif = a_proj[:, 1:] - a_proj[:, :-1]        # [B, F-1]
            L_smooth = torch.mean(dif ** 2, dim=1) / (torch.mean(a_proj ** 2, dim=1) + 1e-8)  # [B]
        else:
            L_smooth = torch.zeros_like(G_harm)

        # --- Coordinate uniformity (only if project enabled & weight > 0) ---
        if self.harm_project_enabled and self.harm_coord_uniform_weight > 0.0:
            du = u[1:] - u[:-1]
            target = (self.harm_axis_bins - 1) / (self.num_channels[self.harm_layer_idx] - 1)
            L_uniform = torch.mean((du - target) ** 2)
        else:
            L_uniform = torch.tensor(0.0, device=device)

        lam_eff = self._effective_lambda()
        score = (
            G_harm
            + self.harm_comb_fraction_weight * comb_frac
            - lam_eff * Rough
            - self.harm_smoothness_weight * L_smooth
            - self.harm_entropy_weight * H
        )  # [B]

        if bool(self.harm_cfg.center_logits):
            score = score - score.mean()

        beta = float(self.harm_cfg.beta)
        theta = float(self.harm_cfg.theta)
        logits = beta * (score - theta)                  # [B]

        # Primary harmonic BCE + (optional) coordinate uniformity regularizer.
        ff_harm = self.ff_loss(logits, labels.float())
        ff_total = ff_harm + self.harm_coord_uniform_weight * L_uniform

        with torch.no_grad():
            ff_accuracy = (
                torch.sum((torch.sigmoid(logits) > 0.5) == labels) / z.shape[0]
            ).item()

        # Scalars for logging (means over batch)
        out = {
            "ff_loss": ff_total,
            "ff_accuracy": ff_accuracy,
            "G_harm_mean": G_harm.mean(),
            "Rough_mean": Rough.mean(),
            "L_smooth_mean": L_smooth.mean(),
            "comb_frac_mean": comb_frac.mean(),
            "H_entropy_mean": H.mean(),
            "lambda_eff": torch.tensor(lam_eff, device=device),
            "coord_uniform": L_uniform.detach(),
            "a_proj": a_proj.detach(),   # [B, F]
            "u_positions": u.detach(),   # [N]
        }
        return out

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
                harm_out = self._calc_harmonic_ff_loss(z, posneg_labels)
                scalar_outputs[f"loss_layer_{idx}"] = harm_out["ff_loss"]
                scalar_outputs[f"ff_accuracy_layer_{idx}"] = harm_out["ff_accuracy"]
                scalar_outputs[f"harmonicity_score_layer_{idx}"] = harm_out["G_harm_mean"]
                scalar_outputs[f"roughness_score_layer_{idx}"] = harm_out["Rough_mean"]
                scalar_outputs[f"roughness_lambda_eff_layer_{idx}"] = harm_out["lambda_eff"]
                scalar_outputs[f"smoothness_layer_{idx}"] = harm_out["L_smooth_mean"]
                scalar_outputs[f"comb_fraction_layer_{idx}"] = harm_out["comb_frac_mean"]
                scalar_outputs[f"entropy_p_f0_layer_{idx}"] = harm_out["H_entropy_mean"]
                scalar_outputs[f"coord_uniform_layer_{idx}"] = harm_out["coord_uniform"]
                scalar_outputs["Loss"] += harm_out["ff_loss"]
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