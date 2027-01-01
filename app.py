import argparse

import matplotlib
matplotlib.use('Agg')

try:
    import gradio as gr
except ImportError:
    gr = None

from mcts_heatmap import (
    list_available_models,
    get_or_load_model,
    run_mcts_analysis,
    render_board_and_heatmap,
    parse_move_string,
)


def _init_state(model_name, human_choice='先手 (1)'):
    game, nnet, meta, warning = get_or_load_model(model_name)
    board = game.getInitBoard()
    human_player = 1 if '先手' in human_choice else -1
    return {
        'model_name': model_name,
        'board': board,
        'player': 1,
        'human_player': human_player,
        'last_move': None,
        'game_over': False,
        'result_text': '',
    }


def _check_ended(game, board, player_to_move):
    r = game.getGameEnded(board, player_to_move)
    if r == 0:
        return False, ''
    if abs(r) < 1e-3:
        return True, '平局 (draw)'
    winner = -player_to_move if r < 0 else player_to_move
    winner_str = '黑棋 (1)' if winner == 1 else '白棋 (-1)'
    return True, f'{winner_str} 获胜'


def _apply_action(game, state, action):
    board = state['board']
    player = state['player']
    n = game.getBoardSize()[0]
    valids = game.getValidMoves(board, player)
    if action < 0 or action >= len(valids) or valids[action] == 0:
        return False, '非法落子'

    if action < n * n:
        state['last_move'] = divmod(action, n)
    else:
        state['last_move'] = None

    board, next_player = game.getNextState(board, player, action)
    state['board'] = board
    state['player'] = next_player

    ended, result_text = _check_ended(game, board, next_player)
    state['game_over'] = ended
    state['result_text'] = result_text
    return True, ''


def _ai_move_if_needed(state, sims, parallel_k):
    if state['game_over']:
        return
    if state['player'] == state['human_player']:
        return

    game, nnet, meta, warning = get_or_load_model(state['model_name'])
    analysis = run_mcts_analysis(
        game, nnet, state['board'], state['player'],
        sims=sims, parallel=(int(parallel_k) > 1), num_parallel=int(parallel_k)
    )
    if analysis is None:
        return
    _apply_action(game, state, analysis['top_action'])


def _analyze_and_render(state, sims, parallel_k):
    game, nnet, meta, warning = get_or_load_model(state['model_name'])
    analysis = None
    if not state['game_over']:
        analysis = run_mcts_analysis(
            game, nnet, state['board'], state['player'],
            sims=sims, parallel=(int(parallel_k) > 1), num_parallel=int(parallel_k)
        )

    fig = render_board_and_heatmap(game, state['board'], state['last_move'], analysis)
    n = game.getBoardSize()[0]
    choices = []

    info = (
        f"**模型**: `{state['model_name']}` "
        f"({meta['arch']}, {meta['board_size']}x{meta['board_size']}, win={meta['win_len']}, r={meta['candidate_radius']})"
    )

    if state['game_over']:
        info += f"\n\n**结果**: {state['result_text']}"
    else:
        valids = game.getValidMoves(state['board'], state['player'])
        for a in range(game.getActionSize()):
            if valids[a] == 1:
                if a == n * n:
                    choices.append('pass')
                else:
                    choices.append(f'{a // n},{a % n}')
        cur_str = '黑棋 (1)' if state['player'] == 1 else '白棋 (-1)'
        info += f"\n\n**当前行棋方**: {cur_str}"
        if analysis is not None:
            tx, ty = analysis['top_xy']
            info += (
                f" | **根节点价值 v**: {analysis['root_value']:.3f}"
                f" | **策略熵 H**: {analysis['policy_entropy']:.3f}"
                f"\n\n**MCTS 首选**: ({tx}, {ty})"
                f" | **pass 访问/概率**: {analysis['pass_visits']} / {analysis['pass_prob']:.3f}"
            )
    if warning:
        info += f"\n\n⚠️ {warning}"

    return fig, choices, info


def on_reset(model_name, human_choice, sims, parallel_k):
    state = _init_state(model_name, human_choice)
    if not state['game_over'] and state['player'] != state['human_player']:
        _ai_move_if_needed(state, sims, int(parallel_k))
    fig, choices, info = _analyze_and_render(state, sims, int(parallel_k))
    return state, fig, gr.update(choices=choices, value=choices[0] if choices else None), info


def on_play(move_str, model_name, sims, parallel_k, state):
    if state is None or state.get('model_name') != model_name:
        state = _init_state(model_name)
        if state['player'] != state['human_player']:
            _ai_move_if_needed(state, sims, int(parallel_k))

    game, nnet, meta, warning = get_or_load_model(model_name)
    n = game.getBoardSize()[0]
    action = parse_move_string(move_str, n)
    extra_err = ''

    if action is None:
        extra_err = '请选择合法坐标 (x,y) 或 pass。'
    elif state['game_over']:
        extra_err = '对局已结束，请点击重置。'
    elif state['player'] != state['human_player']:
        extra_err = '当前不是人类回合。'
    else:
        ok, err = _apply_action(game, state, action)
        if not ok:
            extra_err = err

    if not extra_err and not state['game_over']:
        _ai_move_if_needed(state, sims, int(parallel_k))

    fig, choices, info = _analyze_and_render(state, sims, int(parallel_k))
    if extra_err:
        info += f'\n\n⚠️ {extra_err}'
    return state, fig, gr.update(choices=choices, value=choices[0] if choices else None), info


def on_analyze(model_name, sims, parallel_k, state):
    if state is None or state.get('model_name') != model_name:
        state = _init_state(model_name)
    fig, choices, info = _analyze_and_render(state, sims, int(parallel_k))
    return state, fig, gr.update(choices=choices, value=choices[0] if choices else None), info


def build_demo():
    if gr is None:
        raise ImportError('gradio is not installed. Run: pip install gradio')

    models = list_available_models()
    model_names = list(models.keys())
    default_model = 'dir_k8' if 'dir_k8' in model_names else model_names[0]

    with gr.Blocks(title='Gobang AlphaZero MCTS Demo') as demo:
        gr.Markdown(
            '# Gobang AlphaZero MCTS 交互式演示\n'
            '支持模型切换、并行 MCTS + Virtual Loss、候选点剪枝、MCTS 访问热图、根节点价值与策略熵监控。'
        )
        state = gr.State(None)

        with gr.Row():
            model_dd = gr.Dropdown(choices=model_names, value=default_model, label='模型 checkpoint')
            human_radio = gr.Radio(choices=['先手 (1)', '后手 (-1)'], value='先手 (1)', label='人类执子')
            sims_slider = gr.Slider(minimum=10, maximum=200, value=50, step=10, label='MCTS sims')
            parallel_dd = gr.Dropdown(choices=[1, 2, 4, 8, 16], value=8, label='并行 k')

        with gr.Row():
            reset_btn = gr.Button('重置对局', variant='primary')
            analyze_btn = gr.Button('分析当前局面')

        with gr.Row():
            move_dd = gr.Dropdown(choices=[], label='合法落子 (x,y)')
            play_btn = gr.Button('人类落子')

        info_md = gr.Markdown('点击“重置对局”开始。')
        plot = gr.Plot(label='棋盘 + MCTS 热图')

        demo.load(
            fn=on_reset,
            inputs=[model_dd, human_radio, sims_slider, parallel_dd],
            outputs=[state, plot, move_dd, info_md],
        )
        reset_btn.click(
            fn=on_reset,
            inputs=[model_dd, human_radio, sims_slider, parallel_dd],
            outputs=[state, plot, move_dd, info_md],
        )
        model_dd.change(
            fn=on_reset,
            inputs=[model_dd, human_radio, sims_slider, parallel_dd],
            outputs=[state, plot, move_dd, info_md],
        )
        human_radio.change(
            fn=on_reset,
            inputs=[model_dd, human_radio, sims_slider, parallel_dd],
            outputs=[state, plot, move_dd, info_md],
        )
        play_btn.click(
            fn=on_play,
            inputs=[move_dd, model_dd, sims_slider, parallel_dd, state],
            outputs=[state, plot, move_dd, info_md],
        )
        analyze_btn.click(
            fn=on_analyze,
            inputs=[model_dd, sims_slider, parallel_dd, state],
            outputs=[state, plot, move_dd, info_md],
        )

    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=str, default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share', action='store_true')
    parser.add_argument('--check', action='store_true', help='build UI and exit without launching')
    cli = parser.parse_args()

    if gr is None:
        print('gradio is not installed. Please run: pip install gradio')
        raise SystemExit(1)

    demo = build_demo()
    if cli.check:
        print('Gradio demo built successfully.')
        raise SystemExit(0)

    demo.launch(server_name=cli.host, server_port=cli.port, share=cli.share, inbrowser=True)