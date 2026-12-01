"""
Tela de carregamento para processos demorados.

LoadingOverlay    cobre uma área da interface com "Carregando filtro..." (reticências animadas).
BackgroundRunner  roda o processo em outra thread, para a janela não travar, e controla a tela.

Uso:
    overlay = LoadingOverlay(area_das_imagens)
    runner = BackgroundRunner(overlay)

    runner.submit(lambda: process.apply(image, **values), on_done=self.show_result)
"""
import threading
import tkinter as tk
from typing import Any, Callable

from gui.theme import Frame, Label, WORKSPACE


class LoadingOverlay(tk.Frame):
    """Painel que cobre o widget pai inteiro, com o texto e as reticências em loop."""

    DOTS = ("", ".", "..", "...")
    INTERVAL = 350   # ms entre cada passo das reticências

    def __init__(self, parent, text: str = "Carregando filtro"):
        super().__init__(parent, bg=WORKSPACE)
        box = Frame(self, "Workspace")
        box.place(relx=0.5, rely=0.5, anchor="center")
        Label(box, "WorkspaceTitle", text=text).pack(side="left")
        # largura fixa (3 caracteres), para o texto não "pular" quando as reticências mudam
        self._dots = Label(box, "WorkspaceTitle", width=3)
        self._dots.pack(side="left")
        self._step = 0
        self._job = None

    @property
    def visible(self) -> bool:
        return self._job is not None

    def show(self) -> None:
        self.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.lift()
        self.configure(cursor="watch")
        for child in self.winfo_children():
            self._set_cursor(child, "watch")
        if self._job is None:
            self._step = 0
            self._tick()

    def hide(self) -> None:
        self.place_forget()
        self.configure(cursor="")
        for child in self.winfo_children():
            self._set_cursor(child, "")
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None

    def _set_cursor(self, widget, cursor: str) -> None:
        widget.configure(cursor=cursor)
        for child in widget.winfo_children():
            self._set_cursor(child, cursor)

    def _tick(self) -> None:
        self._dots.configure(text=self.DOTS[self._step % len(self.DOTS)])
        self._step += 1
        self._job = self.after(self.INTERVAL, self._tick)


class BackgroundRunner:
    """
    Executa funções demoradas em uma thread e entrega o resultado na thread da interface
    (o Tkinter não pode ser usado fora dela).

    - A tela de carregamento só aparece se o processo passar de `delay` ms, então filtros
      rápidos não fazem a tela piscar.
    - Se o usuário mexer em um slider enquanto um processo roda, só o resultado do último
      pedido é aplicado; os anteriores são descartados.
    """

    POLL = 20   # ms entre as verificações de término

    def __init__(self, overlay: LoadingOverlay, delay: int = 150):
        self.overlay = overlay
        self.delay = delay
        self._latest = 0
        self._show_job = None

    def submit(self, func: Callable[[], Any], on_done: Callable[[Any], None],
               on_error: Callable[[Exception], None] | None = None) -> None:
        self._latest += 1
        ticket = self._latest
        outcome: dict[str, Any] = {}

        def work() -> None:
            try:
                outcome["value"] = func()
            except Exception as error:   # entregue à interface, que decide o que mostrar
                outcome["error"] = error
            outcome["done"] = True       # por último: a interface só lê depois disso

        threading.Thread(target=work, daemon=True).start()

        if self._show_job is None and not self.overlay.visible:
            self._show_job = self.overlay.after(self.delay, self._show)
        self._poll(ticket, outcome, on_done, on_error)

    def cancel(self) -> None:
        """Descarta o resultado do pedido em andamento (se houver) e esconde a tela."""
        self._latest += 1
        if self._show_job is not None and self._alive():
            self.overlay.after_cancel(self._show_job)
        self._show_job = None
        if self._alive():
            self.overlay.hide()

    def _alive(self) -> bool:
        """False se a tela de carregamento (ou a janela inteira) já foi destruída."""
        try:
            return bool(self.overlay.winfo_exists())
        except tk.TclError:
            return False

    def _show(self) -> None:
        self._show_job = None
        if self._alive():
            self.overlay.show()

    def _poll(self, ticket, outcome, on_done, on_error) -> None:
        if not self._alive() or ticket != self._latest:  # tela fechada ou pedido substituído
            return
        if not outcome.get("done"):
            self.overlay.after(self.POLL, self._poll, ticket, outcome, on_done, on_error)
            return
        if self._show_job is not None:
            self.overlay.after_cancel(self._show_job)
            self._show_job = None
        self.overlay.hide()
        if "error" in outcome:
            if on_error is None:
                raise outcome["error"]
            on_error(outcome["error"])
        else:
            on_done(outcome["value"])
