import torch
from torch import nn
from transformers import T5ForConditionalGeneration, T5Config

class T5ForTimeSeries(T5ForConditionalGeneration):
    def __init__(self, config: T5Config, ts_input_dim=1024):
        super().__init__(config)
        self.ts_projection = nn.Linear(ts_input_dim, config.d_model)
        
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        head_mask=None,
        decoder_head_mask=None,
        cross_attn_head_mask=None,
        encoder_outputs=None,
        past_key_values=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        time_series_inputs=None,
    ):
        if time_series_inputs is not None:
            # print(f"DEBUG: input_ids shape: {input_ids.shape if input_ids is not None else 'None'}")
            # print(f"DEBUG: time_series_inputs shape: {time_series_inputs.shape}")
            # print(f"DEBUG: attention_mask original shape: {attention_mask.shape}")

            # Project time-series data to embedding dimension
            # time_series_inputs: (batch_size, ts_seq_len, ts_input_dim)
            ts_embeds = self.ts_projection(time_series_inputs)
            # print(f"DEBUG: ts_embeds shape: {ts_embeds.shape}")
            
            # Get text embeddings
            if inputs_embeds is None:
                inputs_embeds = self.shared(input_ids)
            # print(f"DEBUG: inputs_embeds (text) shape: {inputs_embeds.shape}")
            
            # Concatenate time-series embeddings and text embeddings
            # We prepend time-series embeddings to text embeddings
            inputs_embeds = torch.cat([ts_embeds, inputs_embeds], dim=1)
            # print(f"DEBUG: inputs_embeds (combined) shape: {inputs_embeds.shape}")
            
            # Update attention mask
            if attention_mask is not None:
                # Create attention mask for time-series part (assuming all valid for now)
                ts_attention_mask = torch.ones(
                    (inputs_embeds.shape[0], ts_embeds.shape[1]),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device
                )
                attention_mask = torch.cat([ts_attention_mask, attention_mask], dim=1)
                # print(f"DEBUG: attention_mask (combined) shape: {attention_mask.shape}")
            
            # If we created inputs_embeds, we should set input_ids to None
            input_ids = None
                
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            head_mask=head_mask,
            decoder_head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            encoder_outputs=encoder_outputs,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    def generate(self, input_ids=None, time_series_inputs=None, attention_mask=None, **kwargs):
        if time_series_inputs is not None:
            ts_embeds = self.ts_projection(time_series_inputs)
            if input_ids is not None:
                inputs_embeds = self.shared(input_ids)
                inputs_embeds = torch.cat([ts_embeds, inputs_embeds], dim=1)
            else:
                inputs_embeds = ts_embeds
            
            if attention_mask is not None:
                ts_attention_mask = torch.ones(
                    (inputs_embeds.shape[0], ts_embeds.shape[1]),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device
                )
                attention_mask = torch.cat([ts_attention_mask, attention_mask], dim=1)
            
            return super().generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)
        
        return super().generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
