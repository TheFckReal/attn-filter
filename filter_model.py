import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


class GenRecEmbedding(nn.Module):
    """
    item_emb + position_emb + whole_basket_emb
    """

    def __init__(
        self,
        num_items: int,
        num_baskets: int,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 512,
        extra_special_tokens: int = 2,
    ):
        """
        Parameters
        ----------
        num_items : int
            Vocabulary size (excluding padding and special tokens).
        num_baskets : int
            Maximum number of baskets per user; controls basket embedding size.
        d_model : int
            Embedding / hidden dimension D.
        dropout : float, optional
            Dropout probability applied after summing embeddings, by default 0.1.
        max_len : int, optional
            Maximum flat item sequence length N; controls positional embedding size,
            by default 512.
        extra_special_tokens : int, optional
            Number of extra special token slots appended to the item vocabulary
            (<bos>, <mask>, ...), by default 2.
        """
        super().__init__()
        # +1 for pad + extra special tokens (<bos>, <mask>, ...)
        self.item_emb = nn.Embedding(num_items + 1 + extra_special_tokens, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)  # learnable P ∈ R^(N×D)
        self.basket_emb = nn.Embedding(
            num_baskets + 1, d_model, padding_idx=0
        )  # learnable W ∈ R^(T×D)
        self.dropout = nn.Dropout(dropout)

    def forward(self, item_ids: torch.Tensor, basket_ids: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        item_ids : torch.Tensor, shape [B, N]
            Flat item id sequence; 0 = padding.
        basket_ids : torch.Tensor, shape [B, N]
            Basket index for each item position; 0 = padding.

        Returns
        -------
        torch.Tensor, shape [B, N, D]
            Combined embeddings h_i = v_i + p_i + w_j followed by dropout.
        """
        N = item_ids.size(1)
        pos = torch.arange(N, device=item_ids.device).unsqueeze(0)  # [1, N]
        x = self.item_emb(item_ids) + self.pos_emb(pos) + self.basket_emb(basket_ids)
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Decoder block (BART-style):
#   1. Causal self-attention
#   2a. Cross-attention with H_I
#   2b. Cross-attention with H_B  (added together)
#   3. FFN
# ---------------------------------------------------------------------------


class GenRecDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn_I = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_B = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        H_I: torch.Tensor,
        H_B: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        mem_I_key_padding_mask: torch.Tensor | None = None,
        mem_B_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        tgt : torch.Tensor, shape [B, K, D]
            Decoder target sequence embeddings.
        H_I : torch.Tensor, shape [B, N, D]
            Item-level encoder hidden states (cross-attention memory).
        H_B : torch.Tensor, shape [B, T, D]
            Basket-level encoder hidden states (cross-attention memory).
        tgt_mask : torch.Tensor or None, shape [K, K]
            Additive causal mask for decoder self-attention
            (upper triangle = -inf).
        tgt_key_padding_mask : torch.Tensor or None, shape [B, K]
            Boolean padding mask for decoder input; True = ignore position.
        mem_I_key_padding_mask : torch.Tensor or None, shape [B, N]
            Boolean padding mask for item encoder output; True = ignore position.
        mem_B_key_padding_mask : torch.Tensor or None, shape [B, T]
            Boolean padding mask for basket encoder output; True = ignore position.

        Returns
        -------
        torch.Tensor, shape [B, K, D]
            Decoder hidden states after causal self-attention,
            dual cross-attention (H_I + H_B), and FFN with residual connections.
        """
        # 1. Causal self-attention
        sa_out, _ = self.self_attn(
            tgt, tgt, tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False
        )
        tgt = self.norm1(tgt + self.drop(sa_out))

        # 2. Dual cross-attention
        ca_I, _ = self.cross_attn_I(tgt, H_I, H_I, key_padding_mask=mem_I_key_padding_mask, need_weights=False)
        ca_B, _ = self.cross_attn_B(tgt, H_B, H_B, key_padding_mask=mem_B_key_padding_mask, need_weights=False)
        tgt = self.norm2(tgt + self.drop(ca_I + ca_B))

        # 3. FFN
        tgt = self.norm3(tgt + self.drop(self.ff(tgt)))
        return tgt


class GenRecDecoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float):
        """
        Parameters
        ----------
        n_layers : int
            Number of stacked ``GenRecDecoderBlock`` layers.
        d_model : int
            Hidden dimension D.
        n_heads : int
            Number of attention heads per block.
        d_ff : int
            Feed-forward inner dimension per block.
        dropout : float
            Dropout probability applied inside each block.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [GenRecDecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(
        self,
        tgt,
        H_I,
        H_B,
        tgt_mask=None,
        tgt_key_padding_mask=None,
        mem_I_key_padding_mask=None,
        mem_B_key_padding_mask=None,
    ):
        """
        Parameters
        ----------
        tgt : torch.Tensor, shape [B, K, D]
            Decoder input embeddings.
        H_I : torch.Tensor, shape [B, N, D]
            Item-level encoder hidden states.
        H_B : torch.Tensor, shape [B, T, D]
            Basket-level encoder hidden states.
        tgt_mask : torch.Tensor or None, shape [K, K]
            Additive causal mask for decoder self-attention.
        tgt_key_padding_mask : torch.Tensor or None, shape [B, K]
            Padding mask for decoder input; True = ignore position.
        mem_I_key_padding_mask : torch.Tensor or None, shape [B, N]
            Padding mask for item encoder memory; True = ignore position.
        mem_B_key_padding_mask : torch.Tensor or None, shape [B, T]
            Padding mask for basket encoder memory; True = ignore position.

        Returns
        -------
        torch.Tensor, shape [B, K, D]
            Decoder hidden states after all ``n_layers`` blocks.
        """
        for layer in self.layers:
            tgt = layer(
                tgt,
                H_I,
                H_B,
                tgt_mask,
                tgt_key_padding_mask,
                mem_I_key_padding_mask,
                mem_B_key_padding_mask,
            )
        return tgt


# ---------------------------------------------------------------------------
# GenRec — full model
# ---------------------------------------------------------------------------


class GenRec(nn.Module):
    """
    Generative Next-Basket Recommendation (RecSys 2023).

    Args:
        num_items:    vocabulary size (excluding padding 0)
        num_baskets:  maximum number of baskets per user
        d_model:      hidden dimension
        n_heads:      attention heads
        n_enc_layers: encoder depth (item- and basket-level share the same depth)
        n_dec_layers: decoder depth
        d_ff:         feed-forward inner dimension (default 4*d_model)
        dropout:      dropout rate
        max_len:      maximum flat item sequence length
        bos_id:       begin-of-sequence token id (default num_items + 1)
    """

    def __init__(
        self,
        num_items: int,
        num_baskets: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_enc_layers: int = 2,
        n_dec_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.1,
        max_len: int = 512,
        bos_id: int | None = None,
        mask_id: int | None = None,
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.bos_id = bos_id if bos_id is not None else num_items + 1
        self.mask_id = mask_id if mask_id is not None else num_items + 2
        self.num_items = num_items
        self.d_model = d_model

        # --- embeddings ---
        self.item_embedding = GenRecEmbedding(
            num_items, num_baskets, d_model, dropout, max_len, extra_special_tokens=2
        )
        # Decoder reuses item_embedding.item_emb (shared M_I) + own positional embeddings.
        self.dec_pos_emb = nn.Embedding(max_len, d_model)

        # --- encoders ---
        self.item_encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model, n_heads, d_ff, dropout, batch_first=True, activation=nn.GELU()
            ),
            num_layers=n_enc_layers,
        )
        self.basket_pos_emb = nn.Embedding(num_baskets + 1, d_model)
        self.basket_encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model, n_heads, d_ff, dropout, batch_first=True, activation=nn.GELU()
            ),
            num_layers=n_enc_layers,
        )

        # --- decoder ---
        self.decoder = GenRecDecoder(n_dec_layers, d_model, n_heads, d_ff, dropout)

        # --- output projection ---
        # self.out_proj = nn.Linear(
        #     d_model, num_items + 1
        # )  # +1 for pad; pad logit masked at inference
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.bias = nn.Parameter(torch.zeros(self.num_items), requires_grad=True)
        self._init_weights()

    def _init_weights(self):
        """
        Apply weight initialization to all submodules.

        - ``nn.Linear``: Xavier uniform for weight; zeros for bias.
        - ``nn.Embedding``: normal(mean=0, std=0.02) for weight;
          the padding row is zeroed out when ``padding_idx`` is set.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode(
        self,
        item_ids: torch.Tensor,  # [B, N]
        basket_ids: torch.Tensor,  # [B, N]
        item_mask: torch.Tensor,  # [B, N]  True = pad
    ):
        """
        Run item- and basket-level encoders over a user's purchase history.

        Parameters
        ----------
        item_ids : torch.Tensor, shape [B, N]
            Flat item id sequence across all historical baskets; 0 = padding.
        basket_ids : torch.Tensor, shape [B, N]
            Basket index (1-based) for each item position; 0 = padding.
            The maximum value determines T (number of distinct baskets).
        item_mask : torch.Tensor, shape [B, N]
            Boolean padding mask for the item sequence; True = ignore position.

        Returns
        -------
        H_I : torch.Tensor, shape [B, N, D]
            Item-level encoder hidden states.
        H_B : torch.Tensor, shape [B, T, D]
            Basket-level encoder hidden states; T = max basket index in batch.
        item_mask : torch.Tensor, shape [B, N]
            Padding mask for items (passed through unchanged).
        basket_mask : torch.Tensor, shape [B, T]
            Padding mask for baskets; True = basket has no real items.
        """
        B = item_ids.size(0)

        # --- Item embeddings ---
        # v_i: raw item embeddings (used for basket aggregation per paper)
        v_I = self.item_embedding.item_emb(item_ids)  # [B, N, D]
        # x_I = v_i + p_i + w_j (full input to item-level encoder)
        x_I = self.item_embedding(item_ids, basket_ids)  # [B, N, D]

        # --- Item-level encoder ---
        H_I = self.item_encoder(x_I, src_key_padding_mask=item_mask)  # [B, N, D]

        # --- Basket aggregation: max-pool raw item embeddings v_i per basket ---
        # (paper: "transform item embeddings within the same basket by max pooling")
        T = int(basket_ids.max().item())
        valid = ~item_mask  # [B, N]  True = real item

        # Vectorised scatter-based max-pool (replaces per-basket Python loop).
        # Map basket indices to 0-based; padding positions (basket_ids==0) are
        # clamped to 0 but masked out via -inf in v_I_masked so they cannot win.
        idx_flat = (basket_ids - 1).clamp(min=0)                   # [B, N]
        idx_exp = idx_flat.unsqueeze(-1).expand_as(v_I)            # [B, N, D]

        v_I_masked = v_I.masked_fill(~valid.unsqueeze(-1), float("-inf"))

        basket_repr = torch.full(
            (B, T, self.d_model), float("-inf"), device=item_ids.device, dtype=v_I.dtype,
        )
        basket_repr.scatter_reduce_(1, idx_exp, v_I_masked, reduce="amax", include_self=True)
        basket_repr = basket_repr.masked_fill(basket_repr == float("-inf"), 0.0)

        basket_counts = torch.zeros(B, T, device=item_ids.device)
        basket_counts.scatter_add_(1, idx_flat, valid.float())

        basket_mask = basket_counts == 0  # [B, T]  True = pad basket

        # --- Basket-level encoder ---
        basket_pos = torch.arange(T, device=item_ids.device).unsqueeze(0)  # [1, T]
        basket_repr = basket_repr + self.basket_pos_emb(basket_pos)
        H_B = self.basket_encoder(basket_repr, src_key_padding_mask=basket_mask)  # [B, T, D]

        return H_I, H_B, item_mask, basket_mask

    def build_decoder_inputs(
        self,
        tgt_ids: torch.Tensor,
        decoder_prefix_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Build decoder input sequences for augmentation-specific supervision.

        Parameters
        ----------
        tgt_ids : torch.Tensor, shape [B, K]
            Gold next-basket item ids (0 = padding, no <bos> prepended).
        decoder_prefix_len : torch.Tensor or None, shape [B]
            Number of ground-truth items from the target basket revealed at
            the start of the decoder input.  The remaining non-padding
            positions are replaced with ``self.mask_id``.  If ``None``,
            all items except the last are revealed (``target_len - 1``).

        Returns
        -------
        torch.Tensor, shape [B, K]
            Decoder input: position 0 holds ``self.bos_id``, positions
            1..visible hold gold items, positions visible+1..target_len-1
            hold ``self.mask_id``, and padding positions remain 0.

        Notes
        -----
        At most ``target_len - 1`` items are ever revealed to prevent the
        decoder from attending to the final target token before predicting it.
        """
        dec_input = torch.zeros_like(tgt_ids)
        target_lens = tgt_ids.ne(0).sum(dim=1)
        max_visible = torch.clamp(target_lens - 1, min=0)
        if decoder_prefix_len is None:
            decoder_prefix_len = max_visible
        else:
            decoder_prefix_len = torch.minimum(decoder_prefix_len, max_visible)

        for row_idx in range(tgt_ids.size(0)):
            tgt_len = int(target_lens[row_idx].item())
            if tgt_len == 0:
                continue
            visible = int(decoder_prefix_len[row_idx].item())
            dec_input[row_idx, 0] = self.bos_id
            if visible > 0:
                dec_input[row_idx, 1 : 1 + visible] = tgt_ids[row_idx, :visible]
            if visible < tgt_len - 1:
                dec_input[row_idx, 1 + visible : tgt_len] = self.mask_id
        return dec_input

    # ------------------------------------------------------------------
    # Decoding (teacher-forced for training)
    # ------------------------------------------------------------------

    def decode(
        self,
        tgt_ids: torch.Tensor,  # [B, K]  shifted target (<bos> + items)
        H_I: torch.Tensor,
        H_B: torch.Tensor,
        item_pad_mask: torch.Tensor,
        basket_pad_mask: torch.Tensor,
        tgt_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the decoder stack and project to vocabulary logits.

        Parameters
        ----------
        tgt_ids : torch.Tensor, shape [B, K]
            Decoder input token ids (<bos> at position 0, then items);
            0 = padding.
        H_I : torch.Tensor, shape [B, N, D]
            Item-level encoder hidden states (cross-attention memory).
        H_B : torch.Tensor, shape [B, T, D]
            Basket-level encoder hidden states (cross-attention memory).
        item_pad_mask : torch.Tensor, shape [B, N]
            Padding mask for encoder item sequence; True = ignore position.
        basket_pad_mask : torch.Tensor, shape [B, T]
            Padding mask for encoder basket sequence; True = ignore position.
        tgt_pad_mask : torch.Tensor or None, shape [B, K]
            Padding mask for decoder input; True = ignore position.

        Returns
        -------
        torch.Tensor, shape [B, K, num_items]
            Raw (unnormalized) logits over real items (index k → item id k+1)
            for each decoder position.
        """
        _, K = tgt_ids.shape
        pos = torch.arange(K, device=tgt_ids.device).unsqueeze(0)
        x = self.item_embedding.item_emb(tgt_ids) + self.dec_pos_emb(pos)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(K, device=tgt_ids.device)

        out = self.decoder(
            x,
            H_I,
            H_B,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            mem_I_key_padding_mask=item_pad_mask,
            mem_B_key_padding_mask=basket_pad_mask,
        )
        out = self.proj(out) @ self.item_embedding.item_emb.weight[1:self.num_items+1].T + self.bias
        return out  # [B, K, V]

    # ------------------------------------------------------------------
    # Forward (training)
    # ------------------------------------------------------------------

    def forward(
        self,
        item_ids: torch.Tensor,  # [B, N]
        basket_ids: torch.Tensor,  # [B, N]
        item_mask: torch.Tensor,  # [B, N]  True = pad
        tgt_ids: torch.Tensor,  # [B, K]  gold items (without <bos>), padded with 0
        decoder_prefix_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Full encode → decode pass for training with teacher forcing.

        Parameters
        ----------
        item_ids : torch.Tensor, shape [B, N]
            Flat historical item id sequence; 0 = padding.
        basket_ids : torch.Tensor, shape [B, N]
            Basket index (1-based) per item position; 0 = padding.
        item_mask : torch.Tensor, shape [B, N]
            Boolean padding mask for item sequence; True = ignore position.
        tgt_ids : torch.Tensor, shape [B, K]
            Gold next-basket item ids (no <bos>); 0 = padding.
        decoder_prefix_len : torch.Tensor or None, shape [B]
            Number of ground-truth target items revealed to the decoder
            (see ``build_decoder_inputs``).  If ``None``, defaults to
            ``target_len - 1`` for each sample.

        Returns
        -------
        torch.Tensor, scalar
            Mean cross-entropy loss computed over all non-padding target
            positions (``ignore_index=-1`` after shifting tgt_ids by -1).
        """
        H_I, H_B, item_pad_mask, basket_pad_mask = self.encode(item_ids, basket_ids, item_mask)
        dec_input = self.build_decoder_inputs(tgt_ids, decoder_prefix_len=decoder_prefix_len)
        logits = self.decode(
            dec_input,
            H_I,
            H_B,
            item_pad_mask,
            basket_pad_mask,
            tgt_pad_mask=dec_input.eq(0),
        )

        # tgt_ids: 0=pad, 1..num_items=items → shift to -1..num_items-1; ignore -1
        shifted = tgt_ids - 1
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            shifted.reshape(-1),
            ignore_index=-1,
        )
        return loss

    # ------------------------------------------------------------------
    # Beam search generation (inference)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        item_ids: torch.Tensor,
        basket_ids: torch.Tensor,
        item_mask: torch.Tensor,
        K: int = 5,
        beam_size: int = 5,
        forbidden_ids: torch.Tensor | None = None,  # [B, F]  out-of-stock items
    ) -> torch.Tensor:
        """
        Autoregressive beam-search decoding (no gradient computation).

        Parameters
        ----------
        item_ids : torch.Tensor, shape [B, N]
            Flat historical item id sequence; 0 = padding.
        basket_ids : torch.Tensor, shape [B, N]
            Basket index (1-based) per item position; 0 = padding.
        item_mask : torch.Tensor, shape [B, N]
            Boolean padding mask for item sequence; True = ignore position.
        K : int, optional
            Number of items to generate for the next basket, by default 5.
        beam_size : int, optional
            Beam width; the ``beam_size`` highest-scoring hypotheses are kept
            at each step, by default 5.
        forbidden_ids : torch.Tensor or None, shape [B, F]
            Per-sample tensor of item ids to suppress (their logits are set to
            -inf before softmax).  Useful for out-of-stock filtering.

        Returns
        -------
        torch.Tensor, shape [B, K]
            Predicted next-basket item ids from the best beam for each sample
            (<bos> token excluded).
        """
        B = item_ids.size(0)

        H_I, H_B, item_pad_mask, basket_pad_mask = self.encode(item_ids, basket_ids, item_mask)

        # Expand encoded baskets and items for beam search: [B*beam, ...]
        H_I = H_I.repeat_interleave(beam_size, dim=0)
        H_B = H_B.repeat_interleave(beam_size, dim=0)
        # Expand padding masks for beam search
        item_pad_mask = item_pad_mask.repeat_interleave(beam_size, dim=0)
        basket_pad_mask = basket_pad_mask.repeat_interleave(beam_size, dim=0)
        if forbidden_ids is not None:
            # Expand forbidden ids for beam search
            forbidden_ids = forbidden_ids.repeat_interleave(beam_size, dim=0)

        # Beam state: [B*beam, step] (initial sequence and scores)
        dec_seq = torch.full(
            (B * beam_size, 1), self.bos_id, dtype=torch.long, device=item_ids.device
        )
        # Only the first beam of each sample is active at step 0; rest = -inf
        scores = torch.full((B * beam_size,), float("-inf"), device=item_ids.device)
        scores[0::beam_size] = 0.0

        for step in range(K):
            logits = self.decode(
                dec_seq, H_I, H_B, item_pad_mask, basket_pad_mask
            )  # [B*beam, step+1, V]
            next_logits = logits[:, -1, :]  # [B*beam, num_items]; index k → item id k+1

            if forbidden_ids is not None:
                # forbidden_ids are original item ids (1-based); 0 = padding (ignore).
                oos_mask = forbidden_ids > 0
                oos = (forbidden_ids - 1).clamp(min=0, max=next_logits.size(1) - 1)
                oos = oos.masked_fill(~oos_mask, 0)
                suppress = torch.zeros_like(next_logits)
                suppress.scatter_(1, oos, oos_mask.float())
                next_logits.masked_fill_(suppress.bool(), float("-inf"))

            # Forbid tokens already generated in this beam (no duplicates).
            # dec_seq stores original item ids (1-based); shift to logit indices (0-based).
            if step > 0:
                already = (dec_seq[:, 1:] - 1).clamp(min=0, max=next_logits.size(1) - 1)
                next_logits.scatter_(1, already, float("-inf"))

            log_probs = F.log_softmax(next_logits, dim=-1)  # [B*beam, V]
            V = log_probs.size(-1)

            # Add current scores
            log_probs = log_probs + scores.unsqueeze(1)  # [B*beam, V]
            log_probs = log_probs.view(B, beam_size * V)  # [B, beam*V]

            top_scores, top_idx = log_probs.topk(beam_size, dim=1)  # [B, beam]

            beam_idx = top_idx // V  # which beam
            token_idx = top_idx % V  # which token

            # Reconstruct sequences
            prev_seq = dec_seq.view(B, beam_size, -1)
            new_seq = torch.cat(
                [
                    prev_seq[torch.arange(B, device=item_ids.device).unsqueeze(1), beam_idx],
                    (token_idx + 1).unsqueeze(-1),  # shift back to original item id (1-based)
                ],
                dim=-1,
            )  # [B, beam, step+2]

            dec_seq = new_seq.view(B * beam_size, -1)
            scores = top_scores.view(B * beam_size)

        # Take best beam for each sample: tokens[1:] (skip <bos>)
        best = dec_seq.view(B, beam_size, -1)[:, 0, 1:]  # [B, K]
        return best
