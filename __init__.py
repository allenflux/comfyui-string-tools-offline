import random
import re
from collections import OrderedDict

from ._offline_memory import check_allocation

_MAX_TEXT_CHARS = 16 * 1024**2
_MAX_INPUTS = 16_384
_MAX_DEBUG_NODES = 128
_MAX_DEBUG_CHOICES = 256


def _check_entries(count, operation, *, bytes_per_entry=128):
    if count > _MAX_INPUTS:
        raise ValueError(f"{operation} supports up to {_MAX_INPUTS:,} entries. Use smaller lists.")
    check_allocation(256 + count * bytes_per_entry, "cpu", operation)


def _flatten(values, operation):
    count = sum(len(value) if isinstance(value, list) else 1 for value in values)
    _check_entries(count, operation)
    result = []
    for value in values:
        if isinstance(value, list):
            result.extend(value)
        else:
            result.append(value)
    return result


def _join(values, separator, operation):
    characters = sum(map(len, values)) + max(0, len(values) - 1) * len(separator)
    if characters > _MAX_TEXT_CHARS:
        raise ValueError(
            f"{operation} exceeds the {_MAX_TEXT_CHARS:,}-character output limit. "
            "Reduce the number of inputs or use a shorter separator."
        )
    check_allocation(characters * 4 + 256, "cpu", operation)
    return separator.join(values)


def _debug_counts(cache, node_id, choice):
    # Counts only affect diagnostics.
    counts, total = cache.get(node_id, (OrderedDict(), 0))
    counts[choice] = counts.get(choice, 0) + 1
    counts.move_to_end(choice)
    if len(counts) > _MAX_DEBUG_CHOICES:
        counts.popitem(last=False)
    total += 1
    if len(node_id) <= 256:
        cache[node_id] = (counts, total)
        cache.move_to_end(node_id)
        if len(cache) > _MAX_DEBUG_NODES:
            cache.popitem(last=False)
    return counts, total

# 真の動的入力を実現するための辞書クラス
class StringToolsOptionalDict(dict):
    def __contains__(self, key: object) -> bool:
        # text_NN 形式のキーなら常に存在するとみなす
        if isinstance(key, str) and re.match(r"text_\d+", key):
            return True
        return super().__contains__(key)

    def __getitem__(self, key):
        if isinstance(key, str) and re.match(r"text_\d+", key):
            return super().get(key, ("STRING", {"forceInput": True}))
        return super().__getitem__(key)

    def get(self, key, default=None):
        if isinstance(key, str) and re.match(r"text_\d+", key):
            return super().get(key, ("STRING", {"forceInput": True}))
        return super().get(key, default)


def sort_kwargs_value(basename, kwargs):
    count = sum(key.startswith(basename) and value is not None for key, value in kwargs.items())
    _check_entries(count, "String Tools collect dynamic inputs")
    basename_dict = {}
    for key, value in kwargs.items():
        if key.startswith(basename) and value is not None:
            parts = key.split("_")
            if len(parts) > 1 and parts[1].isdigit():
                # value がリストの場合は最初の要素を取り出し、そうでなければそのまま文字列化
                if isinstance(value, list):
                    basename_dict[int(parts[1])] = str(value[0]) if value else ""
                else:
                    basename_dict[int(parts[1])] = str(value)

    sorted_basename_dict = sorted(basename_dict.items())
    return list(map(lambda kv: kv[1], sorted_basename_dict))


def get_node(kwargs):
    extra_pnginfo = kwargs.get("extra_pnginfo", None)
    unique_id = kwargs.get("unique_id", None)

    if isinstance(extra_pnginfo, list):
        extra_pnginfo = extra_pnginfo[0] if extra_pnginfo else None
    if isinstance(unique_id, list):
        unique_id = unique_id[0] if unique_id else None

    if extra_pnginfo is None or unique_id is None:
        return None

    workflow = extra_pnginfo.get("workflow", None)
    if workflow is None:
        return None

    node_path = [unique_id]

    def walkdown_node_path(current_path, workflow):
        if not current_path: return None
        node_id = current_path[0]
        node = None
        for n in workflow.get("nodes", []):
            if str(n["id"]) == str(node_id):
                node = n
                break

        if node is None:
            return None

        if node["type"] == "Subgraph" or "subgraph" in node:
            subgraphs_by_id = workflow.get("definitions", {})
            if node["type"] in subgraphs_by_id:
                return walkdown_node_path(current_path[1:], subgraphs_by_id[node["type"]])
        
        return node

    node = walkdown_node_path(node_path, workflow)
    return node


def calculate_weights_from_prompt(prompt, target_node_id, with_weights_classes, weight_prefix="text"):
    _check_entries(len(prompt), "String Tools prompt weights")
    # JS 実装 (index.ts) と同様に ID をフラット化してマッチングするための前処理
    # 末尾の数値IDをキーにしたマップを作成する
    flatten_prompt = {}
    for k, v in prompt.items():
        flatten_id = str(k).split(':')[-1]
        flatten_prompt[flatten_id] = v

    # ターゲットIDも同様に正規化
    target_id_str = str(target_node_id).split(':')[-1]

    memo = {}
    visiting = set()

    def count_leaves(current_id):
        key = str(current_id).split(":")[-1]
        if not key or key not in flatten_prompt:
            return 1
        if key in memo:
            return memo[key]
        if key in visiting or len(visiting) == 128:
            raise ValueError("String Tools prompt weights cannot traverse a cyclic or very deep graph.")
        visiting.add(key)
        try:
            node = flatten_prompt[key]
            relevant_inputs_only = node.get("class_type") in with_weights_classes
            total = 0
            for name, value in node.get("inputs", {}).items():
                if relevant_inputs_only and not (name.startswith(weight_prefix) or name == "text_list"):
                    continue
                if isinstance(value, list) and len(value) >= 2:
                    total += count_leaves(value[0])
                elif relevant_inputs_only:
                    total += 1
            memo[key] = max(1, total)
            return memo[key]
        finally:
            visiting.remove(key)

    weights = {}
    main_node = flatten_prompt.get(target_id_str)
    if not main_node:
        return weights

    main_inputs = main_node.get("inputs", {})
    for key, value in main_inputs.items():
        if key.startswith(weight_prefix) or key == "text_list":
            if isinstance(value, list) and len(value) >= 2:
                weights[key] = count_leaves(value[0])
            else:
                weights[key] = 1
    
    return weights


class StringToolsString:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": (
                    "STRING",
                    {"default": "", "multiline": False, "dynamicPrompts": False},
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, text):
        return (text,)


class StringToolsText:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": (
                    "STRING",
                    {"default": "", "multiline": True, "dynamicPrompts": False},
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, text):
        return (text,)


class StringToolsConcat:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
            },
            "optional": StringToolsOptionalDict({
                "separator": ("STRING", {"forceInput": True}),
            }),
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, **kwargs):
        separator = kwargs.get("separator", "")
        if isinstance(separator, list):
            separator = str(separator[0]) if separator else ""
            
        values = sort_kwargs_value("text", kwargs)
        return (_join(values, separator, "String Tools Concat result"),)


class StringToolsConcatList:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text_list": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "separator": ("STRING", {"forceInput": True}),
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING",)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, text_list=None, separator=None):
        if not text_list: return ("",)
        
        if separator is None:
            sep = "\n"
        elif isinstance(separator, list):
            sep = separator[0] if separator else "\n"
        else:
            sep = str(separator)
        
        flat_list = list(map(str, _flatten(text_list, "String Tools Concat List inputs")))
        return (_join(flat_list, sep, "String Tools Concat List result"),)


class StringToolsRandomChoice:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "forceInput": True}),
            },
            "optional": StringToolsOptionalDict(),
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, **kwargs):
        seed = kwargs.get("seed", 0)
        values = sort_kwargs_value("text", kwargs)
        if not values:
            return ("",)
        random.seed(seed)
        choice = random.choice(values)
        return (choice,)


class StringToolsRandomChoiceList:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "forceInput": True}),
                "text_list": ("STRING", {"forceInput": True}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING",)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, seed=0, text_list=None, **kwargs):
        if not text_list:
            return ("",)
        
        flat_list = _flatten(text_list, "String Tools Random Choice List inputs")
        if not flat_list:
            return ("",)
                
        s = seed[0] if isinstance(seed, list) else seed
        random.seed(s)
        choice = random.choice(flat_list)
        return (choice,)


class StringToolsBalancedChoice(StringToolsRandomChoice):
    debug_counts = OrderedDict()
    debug = False

    @classmethod
    def INPUT_TYPES(s):
        return super().INPUT_TYPES()

    def process(self, **kwargs):
        seed = kwargs.get("seed", 0)
        node = get_node(kwargs)
        
        values = sort_kwargs_value("text", kwargs)
        if not values:
            return ("",)

        if node is None:
            random.seed(seed)
            return (random.choice(values),)
            
        unique_id = kwargs.get("unique_id", None)
        if isinstance(unique_id, list): unique_id = unique_id[0]
        id = str(unique_id) if unique_id is not None else str(node.get("id", ""))

        title = node.get("title", node.get("type", None))
        
        prompt = kwargs.get("prompt", {})
        computed_weights = calculate_weights_from_prompt(
            prompt, id, ["StringToolsRandomChoice", "StringToolsBalancedChoice", "StringToolsRandomChoiceList", "StringToolsBalancedChoiceList"], "text"
        )
        if computed_weights:
            weights = [computed_weights.get(f"text_{i}", 1) for i in range(len(values))]
        else:
            weights = [1] * len(values)

        random.seed(seed)
        choice_idx = random.choices(range(len(values)), weights=weights)[0]
        if self.debug or kwargs.get("debug", False):
            counts, total_count = _debug_counts(self.debug_counts, id, choice_idx)
            total_weight = sum(weights)
            print(f"#{id} {title} (Seed:{seed}):")
            for idx in range(len(values)):
                text = "_".join(["text", str(idx)])
                count = counts.get(idx, 0)
                print(f"\tInput:{text} Weight:{weights[idx]} ({weights[idx] / total_weight * 100}%) - Count:{count} ({count / total_count * 100}%)")

        return (values[choice_idx],)


class StringToolsBalancedChoiceList(StringToolsRandomChoiceList):
    debug_counts = OrderedDict()
    debug = False

    @classmethod
    def INPUT_TYPES(s):
        input_types = super().INPUT_TYPES()
        input_types["optional"] = {
            "weight_list": ("INT", {"forceInput": True})
        }
        return input_types

    def process(self, seed=0, text_list=None, weight_list=None, **kwargs):
        if isinstance(kwargs.get("prompt"), list):
            kwargs["prompt"] = kwargs["prompt"][0]
        if isinstance(kwargs.get("extra_pnginfo"), list):
            kwargs["extra_pnginfo"] = kwargs["extra_pnginfo"][0]
        if isinstance(kwargs.get("unique_id"), list):
            kwargs["unique_id"] = kwargs["unique_id"][0]

        if not text_list:
            return ("",)

        flat_list = _flatten(text_list, "String Tools Balanced Choice List inputs")
        if not flat_list:
            return ("",)

        s = seed[0] if isinstance(seed, list) else seed
        random.seed(s)

        node = get_node(kwargs)
        if node is None:
            return (random.choice(flat_list),)
            
        title = node.get("title", node.get("type", None))
        unique_id = kwargs.get("unique_id", None)
        if isinstance(unique_id, list): unique_id = unique_id[0]
        id = str(unique_id) if unique_id is not None else str(node.get("id", ""))
        
        weights = []
        if weight_list is not None:
            flat_weights = _flatten(weight_list, "String Tools Balanced Choice List weights")
            if len(flat_weights) == len(flat_list):
                weights = flat_weights

        if not weights:
            prompt = kwargs.get("prompt", {})
            computed_weights = calculate_weights_from_prompt(
                prompt, id, ["StringToolsRandomChoice", "StringToolsBalancedChoice", "StringToolsRandomChoiceList", "StringToolsBalancedChoiceList"], "text_list"
            )
            if computed_weights:
                w = computed_weights.get("text_list", 1)
                weights = [w / len(flat_list)] * len(flat_list)
            else:
                weights = [1] * len(flat_list)

        choice_idx = random.choices(range(len(flat_list)), weights=weights)[0]
        if self.debug or kwargs.get("debug", False):
            counts, total_count = _debug_counts(self.debug_counts, id, choice_idx)
            total_weight = sum(weights)
            print(f"#{id} {title} (Seed:{seed}):")
            for idx in range(len(flat_list)):
                count = counts.get(idx, 0)
                print(f"\tInput:{idx} Weight:{weights[idx]} ({weights[idx] / total_weight * 100 if total_weight > 0 else 0}%) - Count:{count} ({count / total_count * 100}%)")

        return (flat_list[choice_idx],)


class StringToolsSeed:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF},
                ),
            }
        }

    RETURN_TYPES = ("INT",)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, seed):
        return (seed,)


class StringToolsStringsToList:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {},
            "optional": StringToolsOptionalDict(),
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "process"
    CATEGORY = "string-tools"

    def process(self, **kwargs):
        values = sort_kwargs_value("text", kwargs)
        return (values,)


NODE_CLASS_MAPPINGS = {
    "StringToolsString": StringToolsString,
    "StringToolsText": StringToolsText,
    "StringToolsConcat": StringToolsConcat,
    "StringToolsConcatList": StringToolsConcatList,
    "StringToolsRandomChoice": StringToolsRandomChoice,
    "StringToolsRandomChoiceList": StringToolsRandomChoiceList,
    "StringToolsBalancedChoice": StringToolsBalancedChoice,
    "StringToolsBalancedChoiceList": StringToolsBalancedChoiceList,
    "StringToolsSeed": StringToolsSeed,
    "StringToolsStringsToList": StringToolsStringsToList,
}

NODE_DISPLAY_NAME_MAPPINGS = {}

WEB_DIRECTORY = "./js"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
