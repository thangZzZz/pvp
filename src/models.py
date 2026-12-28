from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import (
    DebertaV2Model,
    DebertaV2PreTrainedModel,
    PreTrainedModel,
    RobertaModel,
    RobertaPreTrainedModel,
)


@dataclass
class SpanTokenAlignerOutput:
    """
    A data class to store the output of the BinaryTokenClassification model.

    Args:
        logits (torch.FloatTensor, *optional*):
            The logits output by the model.
        loss (torch.FloatTensor, *optional*):
            The computed loss, if labels are provided.
    """

    logits: Optional[torch.FloatTensor] = None
    loss: Optional[torch.FloatTensor] = None


class AutoModelForBinaryTokenClassification:
    """
    A utility class to automatically select and load the appropriate model for binary token classification.

    Methods:
        from_pretrained(model_name_or_path: str, config):
        Load a pretrained model given its name or path and configuration.
    """

    def from_pretrained(model_name_or_path: str, config):
        """
        Load a pretrained model given its name or path and configuration.

        Parameters:
            model_name_or_path (str):
                The name or path of the pretrained model.
            config:
                The configuration for the model.

        Returns:
            A model instance of either RobertaForBinaryTokenClassification or DebertaForBinaryTokenClassification.
        """
        if "roberta" in model_name_or_path:
            return RobertaForBinaryTokenClassification.from_pretrained(
                model_name_or_path, config=config
            )
        elif "deberta" in model_name_or_path:
            return DebertaForBinaryTokenClassification.from_pretrained(
                model_name_or_path, config=config
            )
        else:
            print("Default: Choosing Deberta ..")
            return DebertaForBinaryTokenClassification.from_pretrained(
                model_name_or_path, config=config
            )


class BinaryTokenClassification(nn.Module):
    def forward(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
    ) -> SpanTokenAlignerOutput:
        last_hidden_state = model(input_ids, attention_mask=attention_mask)[0]
        logits = self.classifier(self.dropout(last_hidden_state)).to(torch.float32)

        loss = None
        if labels is not None:
            # mask then correct mean
            new_labels = torch.where(labels == -100, 0.0, labels)
            loss_fct = nn.BCEWithLogitsLoss(reduction="none")
            loss = loss_fct(logits.view(-1), new_labels.view(-1))
            loss = torch.where(labels.view(-1) == -100, 0, loss)
            loss = torch.sum(loss) / (labels != -100).sum()

        return SpanTokenAlignerOutput(logits=logits, loss=loss)

    def group_forward(
        self,
        model: PreTrainedModel,
        group_scales: torch.nn.parameter.Parameter,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
        lan_group_id: torch.Tensor = None,
    ) -> SpanTokenAlignerOutput:
        last_hidden_state = model(input_ids, attention_mask=attention_mask)[0]
        logits = self.classifier(self.dropout(last_hidden_state)).to(torch.float32)

        if labels is not None:
            bs = logits.shape[0]
            new_labels = torch.where(labels == -100, 0.0, labels)
            loss_fct = nn.BCEWithLogitsLoss(reduction="none")
            master_loss = loss_fct(logits.reshape(bs, -1), new_labels.reshape(bs, -1))
            per_sample_loss = torch.where(
                labels.reshape(bs, -1) == -100, 0, master_loss
            ).sum(dim=-1) / (labels != -100).sum(dim=-1)
            loss = group_scales(per_sample_loss, lan_group_id)

        return SpanTokenAlignerOutput(logits=logits, loss=loss)

    def sphere_forward(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
        num_actual_samples: int = None,
    ) -> SpanTokenAlignerOutput:
        last_hidden_state = model(input_ids, attention_mask=attention_mask)[0]
        logits = self.classifier(self.dropout(last_hidden_state)).to(torch.float32)

        loss = None
        if labels is not None:
            bs = logits.shape[0]
            new_labels = torch.where(labels == -100, 0.0, labels)
            loss_fct = nn.BCEWithLogitsLoss(reduction="none")
            master_loss = loss_fct(logits.reshape(bs, -1), new_labels.reshape(bs, -1))
            per_sample_loss = torch.where(
                labels.reshape(bs, -1) == -100, 0, master_loss
            ).sum(dim=-1) / (labels != -100).sum(dim=-1)
            loss = per_sample_loss[
                per_sample_loss.detach().argsort(descending=True, dim=-1)
            ][:num_actual_samples].mean(dim=-1)

        return SpanTokenAlignerOutput(logits=logits, loss=loss)


class DebertaForBinaryTokenClassification(
    DebertaV2PreTrainedModel, BinaryTokenClassification
):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.deberta = DebertaV2Model(config)
        classifier_dropout = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, 1)

        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
    ) -> SpanTokenAlignerOutput:
        return super(DebertaForBinaryTokenClassification, self).forward(
            self.deberta, input_ids, attention_mask, labels
        )


class RobertaForBinaryTokenClassification(
    RobertaPreTrainedModel, BinaryTokenClassification
):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels

        self.roberta = RobertaModel(config, add_pooling_layer=False)
        classifier_dropout = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, 1)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
    ) -> SpanTokenAlignerOutput:
        return super(RobertaForBinaryTokenClassification, self).forward(
            self.roberta, input_ids, attention_mask, labels
        )


class GroupWeight(torch.nn.Module):
    def __init__(self, num_partitions):
        super(GroupWeight, self).__init__()
        self.num_partitions = num_partitions
        group_scales = torch.full((num_partitions,), fill_value=1 / num_partitions)
        self.group_scales = torch.nn.parameter.Parameter(
            data=group_scales, requires_grad=True
        )

    def forward(self, per_sample_loss, lan_group_id):
        samp_weight = torch.nn.functional.softmax(self.group_scales, dim=0)
        weight = torch.mul(
            1.0 / torch.bincount(lan_group_id)[lan_group_id], samp_weight[lan_group_id]
        )
        loss = torch.dot(weight, per_sample_loss)
        return loss
