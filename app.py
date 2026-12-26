"""Steam Finder — веб-интерфейс Gradio. Работает в Colab, локально и на Hugging Face Spaces.

Если models/steam_system.joblib нет или он не читается (другие версии библиотек),
система заново обучается автоматически (~2 минуты при первом запуске).
"""
import os
import gradio as gr
import joblib

MODEL_PATH = 'models/steam_system.joblib'


def load_system():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:  # нет файла или несовместимые версии библиотек
        print(f'Модель не загружена ({type(e).__name__}) — обучаю заново, подождите ~2 минуты...')
        from train_system import build_system
        return build_system()


SYSTEM = load_system()


def fmt(res):
    """Превращает ответ системы в Markdown; ошибки ввода показываются сообщением, а не падением."""
    if not res['ok']:
        return f"⚠️ **Ошибка ввода:** {res['error']}"
    lines = []
    if 'query' in res:
        lines.append(f"**Похожие на:** {res['query']['title']} — {res['query']['genres']}\n")
    if res.get('note'):
        lines.append(f"ℹ️ {res['note']}\n")
    for i, r in enumerate(res['results'], 1):
        conf = f" · P={r['prob']:.2f}" + (' (низкая уверенность)' if r.get('low_confidence') else '') if 'prob' in r else ''
        lines.append(f"{i}. **{r['title']}** — {r['genres']} · цена {r['price']:.0f} · отзывы+ {r['rating']:.0%}{conf}")
        if 'why' in r:
            lines.append(f"   _почему:_ {r['why']}")
    return '\n'.join(lines) or 'Ничего не найдено.'


def do_search(query, k, max_price, free_only):
    mp = None if str(max_price).strip() == '' else max_price
    return fmt(SYSTEM.search(query, k=k, max_price=mp, free_only=free_only))


def do_rec(game_id, k):
    return fmt(SYSTEM.recommend(game_id, k=k))


with gr.Blocks(title='Steam Finder') as demo:
    gr.Markdown('# Steam Finder\nПоиск игр по описанию (на английском) и рекомендации «похожие игры» с объяснением.')
    with gr.Tab('Поиск'):
        q = gr.Textbox(label='Запрос (на английском)', value='cozy farming simulation')
        with gr.Row():
            k1 = gr.Slider(1, 20, value=5, step=1, label='Сколько показать')
            price = gr.Textbox(label='Макс. цена (пусто — без ограничения)')
            free = gr.Checkbox(label='Только бесплатные')
        out1 = gr.Markdown()
        gr.Button('Найти').click(do_search, [q, k1, price, free], out1)
    with gr.Tab('Похожие игры'):
        gid = gr.Textbox(label='Номер игры (#id из выдачи поиска)', value='4381')
        k2 = gr.Slider(1, 20, value=5, step=1, label='Сколько показать')
        out2 = gr.Markdown()
        gr.Button('Рекомендовать').click(do_rec, [gid, k2], out2)

if __name__ == '__main__':
    demo.launch(share=not os.environ.get('SPACE_ID'))
