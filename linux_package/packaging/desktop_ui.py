"""GTK desktop shell that hosts the existing local Workbench web interface."""
from pathlib import Path
from urllib.parse import urlsplit

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
try:
    gi.require_version("WebKit2", "4.1")
except ValueError:
    gi.require_version("WebKit2", "4.0")

from gi.repository import Gdk, Gio, Gtk, WebKit2

APP_ID = "io.github.Trveen.OffroadWorkbench"
TITLE = "Offroad-Workbench V1.1"


def message(parent, text, error=False):
    dialog = Gtk.MessageDialog(
        transient_for=parent, modal=True,
        message_type=Gtk.MessageType.ERROR if error else Gtk.MessageType.INFO,
        buttons=Gtk.ButtonsType.CLOSE, text=TITLE,
    )
    dialog.format_secondary_text(text)
    dialog.run()
    dialog.destroy()


def show_error(text):
    if Gtk.init_check()[0]:
        message(None, text, error=True)


def launch_uri(parent, uri):
    try:
        Gio.AppInfo.launch_default_for_uri(uri, None)
    except Exception as error:
        message(parent, str(error), error=True)


def make_window(application, url, data_dir, env_file, stop):
    window = Gtk.ApplicationWindow(application=application) if application else Gtk.Window()
    window.set_title(TITLE)
    window.set_icon_name("offroad-workbench")
    window.set_default_size(1440, 900)

    header = Gtk.HeaderBar()
    header.set_show_close_button(True)
    header.set_title(TITLE)
    header.set_subtitle("车载三维场景采集重建与可视化")
    window.set_titlebar(header)

    context = WebKit2.WebContext.new_ephemeral()
    view = WebKit2.WebView.new_with_context(context)
    background = Gdk.RGBA()
    background.parse("#111416")
    view.set_background_color(background)
    window.add(view)

    refresh = Gtk.Button.new_from_icon_name("view-refresh-symbolic", Gtk.IconSize.BUTTON)
    refresh.set_tooltip_text("刷新工作台")
    refresh.connect("clicked", lambda *_: view.reload())
    header.pack_start(refresh)

    browser = Gtk.Button.new_with_label("在浏览器中打开")
    browser.connect("clicked", lambda *_: launch_uri(window, url))
    header.pack_end(browser)

    menu_button = Gtk.MenuButton()
    menu_button.set_image(Gtk.Image.new_from_icon_name("open-menu-symbolic", Gtk.IconSize.BUTTON))
    menu_button.set_tooltip_text("工作台选项")
    popover = Gtk.Popover.new(menu_button)
    menu = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
    menu.set_border_width(6)

    def stop_and_close():
        try:
            stop()
        except (OSError, RuntimeError) as error:
            message(window, str(error), error=True)
        else:
            window.close()

    def action(text, callback):
        button = Gtk.Button.new_with_label(text)
        button.get_style_context().add_class("flat")
        def activate(*_):
            popover.popdown()
            callback()
        button.connect("clicked", activate)
        menu.pack_start(button, False, False, 0)

    action("打开工作台数据目录", lambda: launch_uri(window, Path(data_dir).as_uri()))
    action("打开环境配置", lambda: launch_uri(window, Path(env_file).as_uri()))
    action("查看本地访问地址", lambda: message(window, url))
    menu.pack_start(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL), False, False, 3)
    action("停止后台服务并退出", stop_and_close)
    popover.add(menu)
    menu.show_all()
    menu_button.set_popover(popover)
    header.pack_end(menu_button)

    origin = urlsplit(url).netloc

    def navigation(_view, decision, kind):
        if kind not in (WebKit2.PolicyDecisionType.NAVIGATION_ACTION,
                        WebKit2.PolicyDecisionType.NEW_WINDOW_ACTION):
            return False
        uri = decision.get_navigation_action().get_request().get_uri()
        parsed = urlsplit(uri)
        if (parsed.scheme == "http" and parsed.netloc == origin) or uri == "about:blank":
            return False
        if uri.startswith("blob:" + url + "/"):
            return False
        decision.ignore()
        if parsed.scheme in ("http", "https"):
            launch_uri(window, uri)
        return True

    view.connect("decide-policy", navigation)

    def download_started(_context, download):
        def choose_destination(item, suggested):
            chooser = Gtk.FileChooserNative.new("保存工作台导出文件", window, Gtk.FileChooserAction.SAVE,
                                                 "保存", "取消")
            chooser.set_current_name(Path(suggested).name)
            chooser.set_do_overwrite_confirmation(True)
            result = chooser.run()
            if result == Gtk.ResponseType.ACCEPT and chooser.get_filename():
                item.set_allow_overwrite(True)
                item.set_destination(Path(chooser.get_filename()).as_uri())
            else:
                item.cancel()
            chooser.destroy()
            return True
        download.connect("decide-destination", choose_destination)

    context.connect("download-started", download_started)
    view.load_uri(url)
    return window, view


def run_window(url, data_dir, env_file, stop):
    if not Gtk.init_check()[0]:
        raise RuntimeError("未检测到图形桌面，请使用 offroad-workbench --start 启动后台服务。")
    application = Gtk.Application(application_id=APP_ID)

    def activate(app):
        window = app.get_active_window()
        if window is None:
            window, _ = make_window(app, url, data_dir, env_file, stop)
        window.show_all()
        window.present()

    application.connect("activate", activate)
    return application.run([])
