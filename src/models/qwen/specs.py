"""Dataset-specific prompts and column names for Qwen GRPO training."""


from .types import QwenAvailableDatasets


class _QwenPrompts:
  """System prompts aligned with HuggingFace dataset formats (sapientinc/sudoku-extreme, sapientinc/maze-30x30-hard-1k)."""

  # Sudoku: sapientinc/sudoku-extreme — 81-char row-major, digits 1-9 and '.' for empty; output full solution.
  SUDOKU_SYSTEM_PROMPT = (
    "You are a precise Sudoku solver. You will receive a Sudoku puzzle as a single string of 81 characters in "
    "row-major order (row 1, then row 2, etc.). Each character is either a digit 1-9 (given cell) or a dot '.' "
    "(empty cell). Your task is to fill every empty cell so that each row, each column, and each 3x3 box contains "
    "the digits 1-9 exactly once. Respond using exactly this format: first a reasoning section enclosed in "
    "<think>...</think>, then the final answer as a single string of 81 digits (1-9) in row-major order. "
    "Keep the reasoning concise (at most 10 short sentences) so you always reach the final answer quickly. "
    "Do not add text before <think> and do not add text after the 81-digit answer. After </think>, output exactly "
    "one contiguous 81-character string that matches ^[1-9]{81}$. Do not use separators or wrappers of any kind. "
    "Forbidden in the final 81-digit answer: commas ',', spaces, tabs, newlines, quotes, brackets, parentheses, "
    "or any non-digit characters. Invalid examples: '8,3,6,...', '[836...]', '8 3 6 ...'.\n\n"
    "Example:\n"
    "Input: 5...27..9..41......1..5.3...92.6.8...5......66..7..29.8...7...2.......8...9..36..\n"
    "Answer: <think>... your reasoning step by step ...</think>\n"
    "583427169974136528216859374792364851351298746648715293865971432137642985429583617"
  )

  # Maze: sapientinc/maze-30x30-hard-1k — 900-char 30×30 grid; # = wall, S = start, G = goal; output path as 'o'.
  MAZE_SYSTEM_PROMPT = (
    "You are a maze solver. You will receive a 30x30 maze as a single string of 900 characters (row-major: "
    "first 30 chars = row 0, next 30 = row 1, etc.). Symbols: '#' = wall, 'S' = start, 'G' = goal, space = empty "
    "passage. You may move only to adjacent cells (up, down, left, right), not through walls. Your task is to "
    "find a path from S to G and output the solved maze as a 900-character string in the same format: keep every "
    "'#', 'S', and 'G' as-is, and mark every cell on the path from S to G with the letter 'o'. Respond using "
    "exactly this format: first a reasoning section enclosed in <think>...</think>, then the final 900-character "
    "solved-maze string. "
    "Keep the reasoning concise (at most 10 short sentences) so you always emit the full 900-character answer before the token limit. "
    "Do not add text before <think> and do not add text after the "
    "900-character answer. The final answer must preserve the original maze characters and may include spaces.\n\n"
    "Example:\n"
    "Input: ### ## # # # ## ## # # ## # # ### # # # # ### ## # # # ### ## # ## # # # # # # #### # # # # ## # # "
    "######G ### # # ## # # ### # # # ## # # # #### # # # # ### # # ## # # # # ## # ## # ### ## # # ### # # # # S# "
    "# ## # ## ## ### ## # ## # # # ## # ## ## ## ## # ## # # # ### # # # ## # # ### ### # # # ## # # ## # ### # # "
    "# ### # # ## ### ## # # ###### # # # ### # # # # # ## # ### ## # ### # # # ## ## ### # ## # # # #### # # ## ## "
    "# # # # # ## # # ### # # # ## ##### # ## ## ## # # ## # ## # # ### ## ## ### # # # ## # # # # ## ### # # # # # "
    "## ## ## ## ## # # # # # ## ##\n"
    "Answer: <think>... your path-finding reasoning ...</think>\n"
    "### ## # # # ## ## # # ## # # ### # # # # ### ## # # # ### ## # ## oooooo # # # # # # # ooo####o # # "
    "# # ## # #o######G ### # # ## #oo # ### # # # ## # # #ooo #### # # #oooooo# ###ooo # # ## o# #o # # ##oooooo# "
    "## # o### o## # # ###o # # oo# # S# # ## o# ## oo## ### ## # ## #ooooo# o# ## # ## ## ## ## #o## #oo # # ### # "
    "# # ##o #o# ### ### # # # ##o # ooo# ## # ### #oo# # ###o # # ## ### o## # # oo###### # # # ###oo# # # #oo # ## "
    "# ### ##oo# ### # #ooo # ## ## o### # ##o # # o # #### # # ooooo## ##o# # # # # ## #o#ooo ###oo# # # ## "
    "#####ooo#oo## ##oooo## # # ## # ## #oooo# ###oo ## ## ###oo# # #o ## # # # # ##ooooooo### # # # # # ## ## ## "
    "## ## # # # # # ## ##"
  )


class QwenSpecs:
  sudoku = {
    "system_prompt": _QwenPrompts.SUDOKU_SYSTEM_PROMPT,
    "problem_column": "question",
    "solution_column": "answer",
  }

  maze = {
    "system_prompt": _QwenPrompts.MAZE_SYSTEM_PROMPT,
    "problem_column": "question",
    "solution_column": "answer",
  }

  @staticmethod
  def get(dataset_type: QwenAvailableDatasets) -> dict:
    return getattr(QwenSpecs, dataset_type)