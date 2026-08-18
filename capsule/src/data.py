import re
import os
import json
import math
import random
import datasets
from tqdm import tqdm
from functools import partial
from glob import glob
from contextlib import nullcontext
from transformers.utils import logging
from transformers.tokenization_utils import BatchEncoding
from src import add_eos
from transformers.tokenization_utils import PreTrainedTokenizer

logger = logging.get_logger(__name__)

# Import ShareGPTDataCollator - adjust path based on where we're running from
try:
    from utils.data_conversion.sharegpt import ShareGPTDataCollator
except ImportError:
    # If running from activation_beacon directory, need to go up two levels
    import sys
    baseline_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    if baseline_dir not in sys.path:
        sys.path.insert(0, baseline_dir)
    from utils.data_conversion.sharegpt import ShareGPTDataCollator



class Data:
    @staticmethod
    def _process_dataset_with_filter(dataset, process_fn, batched=True, remove_columns=None):
        # load dataset directly
        # dataset = Data._process_dataset_directly(dataset, process_fn, [])
        # dataset = dataset.map(
        #     process_fn,
        #     batched=True,
        #     num_proc=1,
        #     batch_size=32, 
        #     with_indices=True
        # )
        if remove_columns is None:
            remove_columns = dataset.column_names
        
        # Process dataset - use batched=False to allow skipping invalid examples
        dataset = dataset.map(
            process_fn,
            batched=batched,
            num_proc=1,
            with_indices=True,
            remove_columns=None,
            load_from_cache_file=True,
        )
        
        # Filter out examples where input_ids is empty (None or empty list)
        dataset = dataset.filter(lambda x: x.get("input_ids") is not None and len(x.get("input_ids", [])) > 0)

        if remove_columns:
            logger.info(f"remove_columns: {remove_columns}")
            # Keep dataset row id for attention_topk cache/memo and metrics; was dropped before.
            keep_columns = {
                "input_ids",
                "attention_mask",
                "labels",
                "length",
                "index",
                "tool_boundaries",
                "per_tool_boundaries",
                "per_tool_unmask_spans",
            }
            drop_columns = [c for c in dataset.column_names if c not in keep_columns]
            dataset = dataset.remove_columns(drop_columns)
        logger.debug(f"line 65 dataset: {dataset}")
        
        return dataset
    
    def _process_dataset_directly(dataset, process_fn, remove_columns):
        """
        Process dataset directly without using datasets.map() to ensure logging works correctly.
        This avoids buffering issues in multiprocessing contexts.
        
        Args:
            dataset: The dataset to process
            process_fn: The processing function (takes data dict, indices, and returns outputs dict)
            remove_columns: List of column names to remove from the dataset
        
        Returns:
            A new dataset with processed data
        """
        logger.info(f"Processing dataset directly (size: {len(dataset)})...")
        
        # Collect all processed outputs
        all_outputs = {
            "input_ids": [],
            "labels": [],
            "length": [],
            "index": [],
            "tool_boundaries": [],
            "per_tool_boundaries": [],
            "per_tool_unmask_spans": [],
        }
        
        # Process each example directly
        for idx in range(len(dataset)):
            if idx % 100 == 0:
                logger.info(f"Processing example {idx}/{len(dataset)}...")
            
            # Get the example
            example = dataset[idx]
            
            # Prepare data dict in the format expected by processing functions
            # For batched=False, each example is a single item
            if "input_ids" in example:
                # Pretrain data format (already processed)
                data = {'input_ids': [example['input_ids']]}
                indices_list = [idx]
            elif "text" in example:
                # Language modeling format
                data = {'text': [example['text']]}
                indices_list = [idx]
            elif "conversations" in example:
                # Instruction tuning format
                data = {
                    'conversations': [example['conversations']],
                    'system': [example.get('system', '')],
                    'tools': [example.get('tools', '')]
                }
                indices_list = [idx]
            else:
                logger.warning(f"Skipping example {idx}: no recognized data format")
                continue
            
            # Call the processing function
            try:
                outputs = process_fn(data, indices_list)
                
                # Append results to all_outputs
                for key in all_outputs:
                    if key in outputs:
                        all_outputs[key].extend(outputs[key])
                        
            except Exception as e:
                logger.warning(f"Error processing example {idx}: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue
        
        logger.info(f"Direct processing complete. Processed {len(all_outputs.get('input_ids', []))} examples.")
        
        # Create a new dataset from the outputs
        processed_dataset = datasets.Dataset.from_dict(all_outputs)
        return processed_dataset
    
    def _process_pretrain_data(data, indices):
        outputs = {"labels": [], "index": [], "length": []}
        for input_ids, index in zip(data['input_ids'], indices):
            outputs["index"].append(index)
            outputs["length"].append(len(input_ids))
            # NOTE: the labels will be automatically generated in Trainer._prepare_inputs
            outputs["labels"].append(None)
        return outputs

    def _process_language_modeling(data, indices, tokenizer, min_length, max_length):
        outputs = {'input_ids': [], "labels": [], "length": [], "index": []}

        for i, text in enumerate(data['text']):
            # truncate text for faster processing
            encoded = tokenizer(text)
            if len(encoded["input_ids"]) < min_length:
                continue
            elif len(encoded['input_ids']) < max_length:
                encoded = add_eos(encoded, tokenizer.eos_token_id)
            else:
                for k, v in encoded.items():
                    encoded[k] = v[:max_length]

            # NOTE: the labels will be automatically generated in Trainer._prepare_inputs
            encoded["labels"] = None

            for k, v in encoded.items():
                if k in outputs:
                    outputs[k].append(v)
            # length is required for grouping
            outputs["length"].append(len(encoded['input_ids']))
            outputs["index"].append(indices[i])

        return outputs

    def _process_instruction_tuning(
        data,
        indices,
        tokenizer,
        chat_template,
        min_length,
        max_length,
        print_example=True,
        eval_mode=False,
        token_config=None,
        compress_tool_names=True,
        compress_arg_names=True,
        compress_sl_tokens=True,
        salient_tokens_json_path=None,
        salient_positions_json_path=None,
        salient_position_window_frac=0.005,
        salient_position_random_seed=None,
        args_saliency=False,
        args_saliency_path=None,
        args_salience_window_frac=0.005,
        args_salience_window_n=None,
        content_tool_name=False,
        compress_tool_description=False,
        compress_arg_description=False,
        compress_tool_arg_types=False,
        compress_tool_arg_required=False,
        compress_tool_arg_constraints=False,
        compress_tool_arg_extra_fields=False,
        existing_token_position=None,
    ):
        outputs = {
            "input_ids": [],
            "labels": [],
            "length": [],
            "index": [],
            "tool_boundaries": [],
            "per_tool_boundaries": [],
            "per_tool_unmask_spans": [],
        }

        # Create ShareGPTDataCollator instance (this will add tokens if vocab="new")
        collator = ShareGPTDataCollator(
            tokenizer=tokenizer,
            max_length=max_length,
            label_pad_token_id=-100,
            return_tensors="pt",  # Will convert to lists later
            print_examples=print_example,
            compress_tool_names=compress_tool_names,
            compress_arg_names=compress_arg_names,
            compress_sl_tokens=compress_sl_tokens,
            salient_tokens_json_path=salient_tokens_json_path,
            salient_positions_json_path=salient_positions_json_path,
            salient_position_window_frac=salient_position_window_frac,
            salient_position_random_seed=salient_position_random_seed,
            args_saliency=args_saliency,
            args_saliency_path=args_saliency_path,
            args_salience_window_frac=args_salience_window_frac,
            args_salience_window_n=args_salience_window_n,
            content_tool_name=content_tool_name,
            compress_tool_description=compress_tool_description,
            compress_arg_description=compress_arg_description,
            compress_tool_arg_types=compress_tool_arg_types,
            compress_tool_arg_required=compress_tool_arg_required,
            compress_tool_arg_constraints=compress_tool_arg_constraints,
            compress_tool_arg_extra_fields=compress_tool_arg_extra_fields,
            existing_token_position=existing_token_position,
        )
        conversations = data['conversations']
        
        # Check if this is a single example or batched format
        # If conversations[0] is a dict, it's a single conversation (single example format)
        # If conversations[0] is a list, it's batched format (each element is a conversation list)
        if conversations and isinstance(conversations[0], dict):
            # Single example format (from datasets.map with batched=False)
            # Wrap in a list to make it work with the loop below
            conversations_list = [conversations]
            indices_list = [indices] if not isinstance(indices, list) else indices
            # Handle system and tools - convert to single-item lists
            system_list = [data.get('system', '')] if not isinstance(data.get('system'), list) else data.get('system', [''])
            tools_list = [data.get('tools', '')] if not isinstance(data.get('tools'), list) else data.get('tools', [''])
        elif conversations and isinstance(conversations[0], list):
            # Batched format (direct call) - conversations is already a list of conversation lists
            conversations_list = conversations
            indices_list = indices if isinstance(indices, list) else [indices]
            system_list = data.get('system', ['']) if isinstance(data.get('system'), list) else [data.get('system', '')]
            tools_list = data.get('tools', ['']) if isinstance(data.get('tools'), list) else [data.get('tools', '')]
        else:
            # Fallback: treat as single example
            conversations_list = [conversations] if conversations else []
            indices_list = [indices] if not isinstance(indices, list) else indices
            system_list = [data.get('system', '')] if not isinstance(data.get('system'), list) else data.get('system', [''])
            tools_list = [data.get('tools', '')] if not isinstance(data.get('tools'), list) else data.get('tools', [''])

        # Process examples
        for i, msg in enumerate(conversations_list):
            logger.debug(f"Processing instance {i}/{len(conversations_list)}...")
            # Extract system and tools for this example
            system = system_list[i] if i < len(system_list) and system_list[i] else ''
            tools = tools_list[i] if i < len(tools_list) and tools_list[i] else ''
            idx = indices_list[i] if i < len(indices_list) else i

            # NOTE: in evaluation, we only use the first turn in the conversation (pass)
            if eval_mode:
                if len(source) > 1:
                    labels = source[1]['content']
                else:
                    labels = None
                source = source[:1]

            # Prepare batch for ShareGPTDataCollator (single instance)
            batch = [{
                "conversations": msg,
                "system": system,
                "tools": tools,
            }]

            try:
                collator_result = collator(batch, return_tensors="pt")
                if "input_ids" in collator_result:
                    input_ids_tensor = collator_result["input_ids"]
                    labels_tensor = collator_result["labels"]
                    tool_boundaries_tensor = collator_result["tool_boundaries"]
                    per_tool_boundaries_tensor = collator_result.get("per_tool_boundaries")
                    per_tool_unmask_spans_tensor = collator_result.get("per_tool_unmask_spans")
                    # Check if we have valid tensors
                    if not hasattr(input_ids_tensor, 'dim'):
                        logger.warning(f"input_ids is not a tensor: {type(input_ids_tensor)}")
                        continue
                    
                    # Handle tensor shape: could be (batch_size, seq_len) or (seq_len,)
                    if input_ids_tensor.dim() == 2:
                        # 2D tensor: (batch_size, seq_len) - take first item
                        input_ids = input_ids_tensor[0].tolist()
                        if hasattr(labels_tensor, 'dim') and labels_tensor.dim() == 2:
                            labels = labels_tensor[0].tolist()
                        else:
                            labels = labels_tensor.tolist() if hasattr(labels_tensor, 'tolist') else list(labels_tensor)
                    elif input_ids_tensor.dim() == 1:
                        # 1D tensor: (seq_len,) - use directly
                        input_ids = input_ids_tensor.tolist()
                        if hasattr(labels_tensor, 'dim') and labels_tensor.dim() == 1:
                            labels = labels_tensor.tolist()
                        else:
                            labels = labels_tensor[0].tolist() if hasattr(labels_tensor, '__getitem__') else list(labels_tensor)
                    else:
                        logger.warning(f"Unexpected tensor shape for input_ids: {input_ids_tensor.shape}")
                        continue
                    if hasattr(tool_boundaries_tensor, 'dim') and tool_boundaries_tensor.dim() == 2:
                        tool_boundaries = tool_boundaries_tensor[0].tolist()
                    else:
                        tool_boundaries = tool_boundaries_tensor.tolist() if hasattr(tool_boundaries_tensor, 'tolist') else list(tool_boundaries_tensor)
                    # Create BatchEncoding-like dict
                    encoded = BatchEncoding({
                        "input_ids": input_ids,
                        "labels": labels,
                        "tool_boundaries": tool_boundaries,
                    })
                    if per_tool_boundaries_tensor is not None and hasattr(per_tool_boundaries_tensor, 'dim'):
                        if per_tool_boundaries_tensor.dim() == 3:
                            encoded["per_tool_boundaries"] = per_tool_boundaries_tensor[0].tolist()
                        else:
                            encoded["per_tool_boundaries"] = per_tool_boundaries_tensor.tolist()
                    else:
                        # Always set so Arrow batch columns have same length (no tools for this example)
                        encoded["per_tool_boundaries"] = []
                    if per_tool_unmask_spans_tensor is not None and hasattr(per_tool_unmask_spans_tensor, 'dim'):
                        if per_tool_unmask_spans_tensor.dim() == 4:
                            encoded["per_tool_unmask_spans"] = per_tool_unmask_spans_tensor[0].tolist()
                        else:
                            encoded["per_tool_unmask_spans"] = per_tool_unmask_spans_tensor.tolist()
                    else:
                        encoded["per_tool_unmask_spans"] = []
                else:
                    # Skip if no valid output
                    logger.error(f"No 'input_ids' in collator_result. Keys: {list(collator_result.keys()) if isinstance(collator_result, dict) else 'not a dict'}")
                    continue
            except Exception as e:
                logger.warning(f"Error processing instance {i}: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue

            # skip data that not fall in between min_length and max_length
            input_len = len(encoded["input_ids"])
            if min_length is not None and input_len < min_length:
                logger.warning(f"Skipping example {i}: length {input_len} < min_length {min_length}")
                continue
            if max_length is not None and input_len > max_length:
                logger.warning(f"Skipping example {i}: length {input_len} > max_length {max_length}")
                continue
            logger.debug(f"Example {i} passed length check: {input_len} tokens (min={min_length}, max={max_length})")

            if eval_mode:
                encoded["labels"] = labels

            for k, v in encoded.items():
                if k in outputs:
                    outputs[k].append(v)
            outputs['length'].append(len(encoded['input_ids']))
            outputs['index'].append(idx)

        return outputs

    def prepare_train_data(
        data_files=None,
        tokenizer=None,
        max_length=4096,
        min_length=512,
        chat_template="vicuna",
        seed=42,
        cache_dir=None,
        load_from_cache_file=None,
        ignore_index=False,
        ignore_length=False,
        token_config=None,
        print_example=True,
        compress_tool_names=True,
        compress_arg_names=True,
        compress_sl_tokens=True,
        salient_tokens_json_path=None,
        salient_positions_json_path=None,
        salient_position_window_frac=0.02,
        salient_position_random_seed=None,
        args_saliency=False,
        args_saliency_path=None,
        args_salience_window_frac=0.02,
        args_salience_window_n=None,
        content_tool_name=False,
        compress_tool_description=False,
        compress_arg_description=False,
        compress_tool_arg_types=False,
        compress_tool_arg_required=False,
        compress_tool_arg_constraints=False,
        compress_tool_arg_extra_fields=False,
        existing_token_position=None,
    ):
        if data_files is None:
            return None

        if isinstance(data_files, list):
            logger.info(f"Loading training data from {data_files}...")
        elif isinstance(data_files, str):
            logger.info(f"Loading training data from {data_files}...")
            data_files = [data_files]
        else:
            raise ValueError(f"Invalid training data {data_files}!")

        data_2_num_sample = {}
        for data_file in data_files:
            match = re.search("\[(\d*)\]", data_file)
            if match:
                max_sample_num = int(match.group(1))
                data_file = re.sub("\[(\d*)\]", "", data_file)
            else:
                max_sample_num = None
            data_2_num_sample[data_file] = max_sample_num   
        
        random.seed(seed)
        
        train_datasets = []
        for data_file, max_sample_num in data_2_num_sample.items():

            if os.path.isdir(data_file) and os.path.exists(os.path.join(data_file, "dataset_info.json")):
                # the dataset may be save_to_disk in advance
                dataset = datasets.load_from_disk(data_file)
                # Determine process_fn based on dataset content
                column_names = dataset.column_names
                if "text" in column_names:
                    process_fn = partial(
                        Data._process_language_modeling, 
                        tokenizer=tokenizer, 
                        min_length=min_length, 
                        max_length=max_length
                    )
                elif "conversations" in column_names:
                    process_fn = partial(
                        Data._process_instruction_tuning,
                        tokenizer=tokenizer,
                        chat_template=chat_template,
                        min_length=min_length,
                        max_length=max_length,
                        print_example=print_example,
                        compress_tool_names=compress_tool_names,
                        compress_arg_names=compress_arg_names,
                        compress_sl_tokens=compress_sl_tokens,
                        salient_tokens_json_path=salient_tokens_json_path,
                        salient_positions_json_path=salient_positions_json_path,
                        salient_position_window_frac=salient_position_window_frac,
                        salient_position_random_seed=salient_position_random_seed,
                        args_saliency=args_saliency,
                        args_saliency_path=args_saliency_path,
                        args_salience_window_frac=args_salience_window_frac,
                        args_salience_window_n=args_salience_window_n,
                        content_tool_name=content_tool_name,
                        compress_tool_description=compress_tool_description,
                        compress_arg_description=compress_arg_description,
                        compress_tool_arg_types=compress_tool_arg_types,
                        compress_tool_arg_required=compress_tool_arg_required,
                        compress_tool_arg_constraints=compress_tool_arg_constraints,
                        compress_tool_arg_extra_fields=compress_tool_arg_extra_fields,
                        existing_token_position=existing_token_position,
                    )
                else:
                    raise ValueError(f"Found neither 'text' nor 'conversations' in the loaded dataset from {data_file}!")
                
                dataset = Data._process_dataset_with_filter(
                    dataset,
                    process_fn,
                    batched=True,
                    remove_columns=dataset.column_names
                )

            else:
                # the dataset is a json file
                dataset = datasets.load_dataset('json', data_files=data_file, split='train', cache_dir=cache_dir)

                column_names = dataset.column_names
                if "text" in column_names:
                    process_fn = partial(
                        Data._process_language_modeling, 
                        tokenizer=tokenizer, 
                        min_length=min_length, 
                        max_length=max_length
                    )
                elif "conversations" in column_names:
                    process_fn = partial(
                        Data._process_instruction_tuning,
                        tokenizer=tokenizer,
                        chat_template=chat_template,
                        min_length=min_length,
                        max_length=max_length,
                        print_example=print_example,
                        compress_tool_names=compress_tool_names,
                        compress_arg_names=compress_arg_names,
                        compress_sl_tokens=compress_sl_tokens,
                        salient_tokens_json_path=salient_tokens_json_path,
                        salient_positions_json_path=salient_positions_json_path,
                        salient_position_window_frac=salient_position_window_frac,
                        salient_position_random_seed=salient_position_random_seed,
                        args_saliency=args_saliency,
                        args_saliency_path=args_saliency_path,
                        args_salience_window_frac=args_salience_window_frac,
                        args_salience_window_n=args_salience_window_n,
                        content_tool_name=content_tool_name,
                        compress_tool_description=compress_tool_description,
                        compress_arg_description=compress_arg_description,
                        compress_tool_arg_types=compress_tool_arg_types,
                        compress_tool_arg_required=compress_tool_arg_required,
                        compress_tool_arg_constraints=compress_tool_arg_constraints,
                        compress_tool_arg_extra_fields=compress_tool_arg_extra_fields,
                        existing_token_position=existing_token_position,
                    )
                else:
                    raise ValueError(f"Found neither 'text' nor 'conversations' in the training data!")

                # Use direct processing instead of datasets.map() to ensure logging works
                # dataset = Data._process_dataset_directly(dataset, process_fn, dataset.column_names)
                dataset = Data._process_dataset_with_filter(
                    dataset,
                    process_fn,
                    batched=True,
                    remove_columns=dataset.column_names
                )
            if max_sample_num is not None and len(dataset) > max_sample_num:
                dataset = dataset.train_test_split(max_sample_num, seed=seed)["test"]

            # index column is useless in training
            if "index" in dataset.column_names and ignore_index:
                dataset = dataset.remove_columns(["index"])
            if "length" in dataset.column_names and ignore_length:
                dataset = dataset.remove_columns(["length"])

            train_datasets.append(dataset)
            if print_example:
                for i, example in enumerate(dataset):
                    logger.info(f"------ Example {i} ------")
                    Data._print_data_example(
                        example["input_ids"], 
                        example["labels"], 
                        tokenizer, 
                        label_pad_token_id=-100, 
                        print_example=print_example
                    )

        dataset = datasets.concatenate_datasets(train_datasets)

        return dataset

    def prepare_eval_data(
        data_files=None,
        tokenizer=None,
        max_length=4096,
        min_length=512,
        chat_template="vicuna",
        max_eval_num=None,
        cache_dir=None,
        seed=42,
        load_from_cache_file=None,
        ignore_index=False,
        ignore_length=False,
        token_config=None,
        print_example=True,
        compress_tool_names=True,
        compress_arg_names=True,
        compress_sl_tokens=True,
        salient_tokens_json_path=None,
        salient_positions_json_path=None,
        salient_position_window_frac=0.02,
        salient_position_random_seed=None,
        args_saliency=False,
        args_saliency_path=None,
        args_salience_window_frac=0.02,
        args_salience_window_n=None,
        content_tool_name=False,
        compress_tool_description=False,
        compress_arg_description=False,
        compress_tool_arg_types=False,
        compress_tool_arg_required=False,
        compress_tool_arg_constraints=False,
        compress_tool_arg_extra_fields=False,
        existing_token_position=None,
    ):
        if data_files is None:
            return None

        random.seed(seed)

        if max_eval_num is not None:
            dataset = datasets.load_dataset('json', data_files=data_files, split=f'train[:{max_eval_num}]', cache_dir=cache_dir)
        else:
            dataset = datasets.load_dataset('json', data_files=data_files, split='train', cache_dir=cache_dir)

        column_names = dataset.column_names
        if "text" in column_names:
            process_fn = partial(
                Data._process_language_modeling, 
                tokenizer=tokenizer, 
                min_length=min_length, 
                max_length=max_length
            )
        elif "conversations" in column_names:
            process_fn = partial(
                Data._process_instruction_tuning,
                tokenizer=tokenizer,
                chat_template=chat_template,
                min_length=min_length,
                max_length=max_length,
                eval_mode=False,
                print_example=print_example,
                compress_tool_names=compress_tool_names,
                compress_arg_names=compress_arg_names,
                compress_sl_tokens=compress_sl_tokens,
                salient_tokens_json_path=salient_tokens_json_path,
                salient_positions_json_path=salient_positions_json_path,
                salient_position_window_frac=salient_position_window_frac,
                salient_position_random_seed=salient_position_random_seed,
                args_saliency=args_saliency,
                args_saliency_path=args_saliency_path,
                args_salience_window_frac=args_salience_window_frac,
                args_salience_window_n=args_salience_window_n,
                content_tool_name=content_tool_name,
                compress_tool_description=compress_tool_description,
                compress_arg_description=compress_arg_description,
                compress_tool_arg_types=compress_tool_arg_types,
                compress_tool_arg_required=compress_tool_arg_required,
                compress_tool_arg_constraints=compress_tool_arg_constraints,
                compress_tool_arg_extra_fields=compress_tool_arg_extra_fields,
                existing_token_position=existing_token_position,
            )
        else:
            raise ValueError(f"Found neither 'text' nor 'conversations' in the training data!")

        # Use direct processing instead of datasets.map() to ensure logging works
        # dataset = Data._process_dataset_directly(dataset, process_fn, dataset.column_names)
        dataset = Data._process_dataset_with_filter(
            dataset,
            process_fn,
            batched=True,
            remove_columns=dataset.column_names
        )
        if "index" in dataset.column_names and ignore_index:
            dataset = dataset.remove_columns(["index"])
        if "length" in dataset.column_names and ignore_length:
            dataset = dataset.remove_columns(["length"])

        return dataset

    
    def _print_data_example(
        input_ids: list[int], 
        labels: list[int], 
        tokenizer: PreTrainedTokenizer,
        label_pad_token_id: int = -100,
        print_example: bool = True,
    ) -> None:
        """Print data example with input_ids, labels, and label id-to-string mapping."""
        if not print_example:
            return
        valid_labels = list(filter(lambda x: x != label_pad_token_id, labels))
        logger.info("input_ids:\n{}".format(input_ids))
        logger.info("inputs:\n{}".format(tokenizer.decode(input_ids, skip_special_tokens=False)))
        logger.info("label_ids:\n{}".format(labels))
        logger.info(f"labels:\n{tokenizer.decode(valid_labels, skip_special_tokens=False)}")
        logger.info(f"input length: {len(input_ids)}")
        logger.info(f"valid label length: {len(valid_labels)}\n\n")
        # Print id-to-string mapping for valid labels
        if valid_labels:
            label_tokens = tokenizer.convert_ids_to_tokens(valid_labels)
            logger.info("label_id_to_string_mapping:\n")
            # Create table-like format
            table_rows = []
            for idx, (token_id, token_str) in enumerate(zip(valid_labels, label_tokens)):
                table_rows.append(f"  [{idx:4d}] {token_id:6d} -> {repr(token_str)}")
            logger.info("\n".join(table_rows))
        else:
            logger.warning(f"No valid labels found (all {len(labels)} labels are {label_pad_token_id})")
