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

        # Frequency mapping: unit index i -> base_freq + i (Hz)
        self.base_freq = getattr(self.opt.model, "base_freq_hz", 20)
        self.harmonic_topk = int(getattr(self.opt.model, "harmonic_topk", -1))

        # Initialize the model.
        self.model = nn.ModuleList([nn.Linear(784, self.num_channels[0])])
        for i in range(1, len(self.num_channels)):
            self.model.append(nn.Linear(self.num_channels[i - 1], self.num_channels[i]))

        # Initialize forward-forward loss.
        self.ff_loss = nn.BCEWithLogitsLoss()

        # Initialize peer normalization loss.
        self.running_means = [
            torch.zeros(self.num_channels[i], device=self.opt.device) + 0.5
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

        # Learnable per-layer affine to map "goodness" -> logits.
        self.goodness_scale = nn.ParameterList(
            [nn.Parameter(torch.tensor(1.0)) for _ in range(self.opt.model.num_layers)]
        )
        self.goodness_bias = nn.ParameterList(
            [nn.Parameter(torch.tensor(0.0)) for _ in range(self.opt.model.num_layers)]
        )
        # Learnable per-layer energy penalty alpha >= 0 for amplitude-weighted harmonicity:
        # H = cross_harmonic_affinity - alpha * total_energy
        alpha_init = float(getattr(self.opt.model, "harmonic_alpha_init", 0.25))
        self.goodness_alpha = nn.ParameterList(
            [
                nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
                for _ in range(self.opt.model.num_layers)
            ]
        )

        # Initialize weights.
        self._init_weights()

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

    def _calc_harmonic_affinity(self, z, base_freq=None):
        """
        Amplitude-weighted cross-harmonic affinity (no energy normalization).
        Returns:
          - S: cross-harmonic sum (promotes harmonic structure)
          - E: total energy (penalizes loud dissonance when combined with alpha)
        Optionally keeps only top-K amplitudes per sample (if configured) when
        computing S/E to emphasize prominent partials.
        """
        if base_freq is None:
            base_freq = self.base_freq

        # a >= 0 (post-ReLU)
        a = z
        B, C = a.shape
        device = a.device
        dtype = a.dtype

        # Optional top-K mask for the loss computation only
        if self.harmonic_topk is not None and self.harmonic_topk > 0 and self.harmonic_topk < C:
            with torch.no_grad():
                vals, idxs = torch.topk(a, k=self.harmonic_topk, dim=1)
                mask = torch.zeros_like(a)
                mask.scatter_(1, idxs, 1.0)
            a_eff = a * mask
        else:
            a_eff = a

        idx = torch.arange(C, device=device, dtype=torch.long)  # [C]

        # Only cross-harmonic partners (exclude self-term m=1)
        multipliers = torch.tensor([2, 3, 4, 5], device=device, dtype=torch.long)
        m_weights = 1.0 / multipliers.to(dtype)

        # Subharmonics
        divisors = torch.tensor([2, 3], device=device, dtype=torch.long)
        d_weights = 1.0 / divisors.to(dtype)

        # Small detuning tolerance: gather [j-1, j, j+1] with triangular weights
        detune_offsets = torch.tensor([-1, 0, 1], device=device, dtype=torch.long)
        detune_w = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=dtype)

        partners_sum = torch.zeros(B, C, device=device, dtype=dtype)

        # Multiples: j = m*i + (m-1)*base_freq
        if multipliers.numel() > 0:
            for m, w in zip(multipliers, m_weights):
                j_center = m * idx + (m - 1) * base_freq  # [C]
                for o, ow in zip(detune_offsets, detune_w):
                    j = j_center + o
                    valid = (j >= 0) & (j < C)
                    if valid.any():
                        j_clamped = torch.clamp(j, 0, C - 1)
                        amp_j = a_eff.index_select(1, j_clamped)  # [B, C]
                        valid_f = valid.to(dtype).unsqueeze(0)  # [1, C]
                        partners_sum += (w * ow) * amp_j * valid_f

        # Subharmonics: j ≈ (i + base_freq)/d - base_freq
        if divisors.numel() > 0:
            for d, w in zip(divisors, d_weights):
                j_center = torch.round(
                    ((idx.to(dtype) + base_freq) / d.to(dtype)) - base_freq
                ).to(torch.long)
                for o, ow in zip(detune_offsets, detune_w):
                    j = j_center + o
                    valid = (j >= 0) & (j < C)
                    if valid.any():
                        j_clamped = torch.clamp(j, 0, C - 1)
                        amp_j = a_eff.index_select(1, j_clamped)  # [B, C]
                        valid_f = valid.to(dtype).unsqueeze(0)  # [1, C]
                        partners_sum += (w * ow) * amp_j * valid_f

        # Cross-harmonic affinity and energy (both amplitude sensitive)
        S = torch.sum(a_eff * partners_sum, dim=1)  # [B]
        E = torch.sum(a_eff * a_eff, dim=1)         # [B]
        return S, E

    def _calc_ff_loss(self, layer_idx, z, labels):
        """
        Amplitude-sensitive "goodness":
          H = cross_harmonic_affinity(z) - alpha[layer] * energy(z)
        This encourages loud and harmonic patterns and penalizes loud, dissonant ones.
        """
        S, E = self._calc_harmonic_affinity(z)
        alpha = F.softplus(self.goodness_alpha[layer_idx])  # >= 0
        H = S - alpha * E  # [B]

        scale = F.softplus(self.goodness_scale[layer_idx]) + 1e-3  # > 0
        bias = self.goodness_bias[layer_idx]
        logits = scale * H + bias

        ff_loss = self.ff_loss(logits, labels.float())

        with torch.no_grad():
            ff_accuracy = (
                torch.sum((torch.sigmoid(logits) > 0.5) == labels) / z.shape[0]
            ).item()
        return ff_loss, ff_accuracy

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
            z = self.act_fn.apply(z)  # ReLU; we use post-activation pre-norm for FF loss

            if self.opt.model.peer_normalization > 0:
                peer_loss = self._calc_peer_normalization_loss(idx, z)
                scalar_outputs["Peer Normalization"] += peer_loss
                scalar_outputs["Loss"] += self.opt.model.peer_normalization * peer_loss

            ff_loss, ff_accuracy = self._calc_ff_loss(idx, z, posneg_labels)
            scalar_outputs[f"loss_layer_{idx}"] = ff_loss
            scalar_outputs[f"ff_accuracy_layer_{idx}"] = ff_accuracy
            scalar_outputs["Loss"] += ff_loss

            # Detach to stop gradients to earlier layers, as in FF training.
            z = z.detach()

            # Normalize for the next layer's input
            z = self._layer_norm(z)

        scalar_outputs = self.forward_downstream_classification_model(
            inputs, labels, scalar_outputs=scalar_outputs
        )

        return scalar_outputs

    def forward_downstream_classification_model(
        self, inputs, labels, scalar_outputs=None,
    ):
        if scalar_outputs is None:
            scalar_outputs = {
                "Loss": torch.zeros(1, device=self.opt.device),
            }

        z = inputs["neutral_sample"]
        z = z.reshape(z.shape[0], -1)
        z = self._layer_norm(z)

        input_classification_model = []

        with torch.no_grad():
            for idx, layer in enumerate(self.model):
                z = layer(z)
                z = self.act_fn.apply(z)
                # Use normalized activations for the downstream classifier pathway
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
    """
    Standard ReLU behavior (mask gradient for negative inputs).

    Rationale:
    - Sparse, non-negative activations are better interpretable as "amplitude spectra".
    - Masked gradients encourage sparser, more tonal patterns than passing gradients through negatives.
    """

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        (inp,) = ctx.saved_tensors
        mask = (inp > 0).to(grad_output.dtype)
        return grad_output * mask