import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Window
import Guance.Presentation 1.0
import "."

ApplicationWindow {
    id: window
    objectName: "guanceWindow"
    visible: true
    width: 540
    height: 380
    minimumWidth: 340
    minimumHeight: 220
    title: "掼策"
    color: Theme.canvas
    property bool mainCloseRequested: false
    property bool floatingCloseInProgress: false
    property string mainSizeMode: "fit"
    property bool mainApplyingGeometry: false
    property bool mainRestoringLayout: false
    property bool mainSavingLayout: false
    property bool mainLayoutDirty: false
    property int mainLastProgW: -1
    property int mainLastProgH: -1
    property int mainLastProgX: -2147483648
    property int mainLastProgY: -2147483648
    readonly property bool isAlwaysOnTop: !!(viewModel && viewModel.alwaysOnTop)
    property string snapToastText: ""
    property bool snapToastError: false

    Timer {
        id: snapToastTimer
        interval: 3500
        repeat: false
        onTriggered: window.snapToastText = ""
    }

    function applyAlwaysOnTop() {
        if (viewModel && typeof viewModel.apply_window_topmost === "function")
            viewModel.apply_window_topmost(window, window.isAlwaysOnTop)
    }

    function showSnapToast(msg, isError) {
        window.snapToastText = String(msg || "")
        window.snapToastError = !!isError
        if (window.snapToastText !== "")
            snapToastTimer.restart()
    }

    function snapBesideGame() {
        if (!viewModel || typeof viewModel.compute_snap_beside_game !== "function") {
            showSnapToast("当前环境不支持自动贴靠大掼蛋", true)
            return
        }
        const res = viewModel.compute_snap_beside_game(window)
        if (!res || !res.ok) {
            showSnapToast((res && res.message) ? res.message : "未能贴靠大掼蛋窗口", true)
            return
        }
        const sideSnap = res.side === "right" || res.side === "left"
        const area = mainWorkArea()
        const frameAllowance = 36
        const contentMaxHeight = area ? Math.max(window.minimumHeight, area.height - frameAllowance) : 760
        mainApplyingGeometry = true
        mainSizeMode = sideSnap ? "fit" : "manual"
        mainFitTimer.stop()
        window.width = Math.max(window.minimumWidth, Number(res.width || window.width))
        window.height = sideSnap
            ? desiredAutoHeight(contentMaxHeight)
            : Math.max(window.minimumHeight, Number(res.height || window.height))
        window.x = Number(res.x || window.x)
        let nextY = Number(res.y || window.y)
        if (sideSnap && area && nextY + window.height > area.y + contentMaxHeight)
            nextY = Math.max(area.y, area.y + contentMaxHeight - window.height)
        window.y = nextY
        mainApplyingGeometry = false
        recordMainProgGeometry()
        if (sideSnap)
            mainFitTimer.restart()
        mainLayoutDirty = true
        saveMainLayout()
        showSnapToast(res.message || "已贴靠至大掼蛋旁（无遮挡）", false)
    }

    Binding {
        target: Theme
        property: "dark"
        value: viewModel.themeMode === "dark"
            || (viewModel.themeMode === "system" && Qt.styleHints.colorScheme === Qt.Dark)
    }

    Timer {
        id: mainFitTimer
        objectName: "mainFitTimer"
        interval: 45
        repeat: false
        onTriggered: window.fitMainContent()
    }

    Timer {
        id: mainLayoutSaveTimer
        objectName: "mainLayoutSaveTimer"
        interval: 160
        repeat: false
        onTriggered: window.saveMainLayout()
    }

    function mainWorkArea() {
        if (typeof viewModel.screen_work_area === "function") {
            const area = viewModel.screen_work_area(window)
            if (area && Number(area.width) > 0 && Number(area.height) > 0)
                return {x: Number(area.x || 0), y: Number(area.y || 0), width: Number(area.width), height: Number(area.height)}
        }
        return null
    }

    function recordMainProgGeometry() {
        mainLastProgW = Math.round(window.width)
        mainLastProgH = Math.round(window.height)
        mainLastProgX = Math.round(window.x)
        mainLastProgY = Math.round(window.y)
    }

    function scheduleMainLayoutSave() {
        if (window.visible && !mainApplyingGeometry && !mainRestoringLayout && !mainCloseRequested) {
            mainLayoutDirty = true
            mainLayoutSaveTimer.restart()
        }
    }

    function saveMainLayout() {
        if (!mainLayoutDirty)
            return
        mainLayoutDirty = false
        if (typeof viewModel.save_main_layout !== "function")
            return
        mainSavingLayout = true
        viewModel.save_main_layout({
            saved: true,
            sizeMode: mainSizeMode,
            x: Math.round(window.x),
            y: Math.round(window.y),
            width: Math.round(window.width),
            height: Math.round(window.height)
        })
        mainSavingLayout = false
    }

    function desiredAutoHeight(contentMaxHeight) {
        const chrome = mainHeader.height + stack.anchors.topMargin + stack.anchors.bottomMargin + 14
        if (viewModel.page === "assistant") {
            const inner = assistantPage ? Number(assistantPage.desiredContentHeight || 220) : 220
            const minAssistantH = (!viewModel.boardAvailable && viewModel.splitLayout !== "stacked")
                ? 380
                : window.minimumHeight
            return Math.min(contentMaxHeight, Math.max(minAssistantH, Math.ceil(chrome + inner)))
        }
        if (viewModel.page === "stats") {
            const innerStats = statsPage ? Number(statsPage.desiredContentHeight || 360) : 360
            return Math.min(contentMaxHeight, Math.max(320, Math.ceil(chrome + innerStats)))
        }
        return Math.min(contentMaxHeight, Math.max(540, Math.min(760, Math.floor(contentMaxHeight * 0.80))))
    }

    function fitMainContent() {
        if (mainSizeMode !== "fit" || mainRestoringLayout || mainCloseRequested)
            return
        if (mainLastProgH > 0 && Math.abs(Math.round(window.height) - mainLastProgH) >= 2) {
            mainSizeMode = "manual"
            scheduleMainLayoutSave()
            return
        }
        const area = mainWorkArea()
        const frameAllowance = 36
        const contentMaxHeight = area ? Math.max(window.minimumHeight, area.height - frameAllowance) : 760
        const targetH = desiredAutoHeight(contentMaxHeight)
        if (Math.abs(window.height - targetH) < 6)
            return
        mainApplyingGeometry = true
        window.height = targetH
        if (area) {
            if (viewModel.splitLayout === "stacked") {
                window.y = Math.max(area.y, area.y + area.height - window.height - frameAllowance)
            } else if (window.y + window.height > area.y + contentMaxHeight) {
                window.y = Math.max(area.y, area.y + contentMaxHeight - window.height)
            }
        }
        mainApplyingGeometry = false
        mainLastProgH = Math.round(window.height)
        mainLastProgY = Math.round(window.y)
    }

    function requestMainFit() {
        if (mainSizeMode === "fit" && !mainRestoringLayout && !mainCloseRequested)
            mainFitTimer.restart()
    }

    function placeSplitLayout(forceReset) {
        const area = mainWorkArea()
        const wide = viewModel.splitLayout === "stacked"
        const frameAllowance = 36
        const saved = (!forceReset && typeof viewModel.mainLayout === "object" && viewModel.mainLayout)
            ? viewModel.mainLayout : null

        mainRestoringLayout = true
        mainApplyingGeometry = true
        if (area) {
            const contentHeight = Math.max(1, area.height - frameAllowance)
            window.minimumWidth = Math.min(340, area.width)
            window.minimumHeight = Math.min(220, contentHeight)
            // Always default to auto-fitting content height on launch while preserving
            // any saved horizontal width & screen position.
            mainSizeMode = "fit"
            if (saved && saved.saved && Number(saved.width || 0) > 0) {
                window.width = Math.min(area.width, Math.max(window.minimumWidth, Number(saved.width)))
            } else {
                window.width = wide
                    ? Math.min(Math.max(1, area.width - 8), Math.max(760, Math.min(1120, Math.floor(area.width * 0.68))))
                    : Math.min(area.width, Math.max(520, Math.min(600, Math.floor(area.width * 0.30))))
            }
            window.height = desiredAutoHeight(contentHeight)
            if (saved && saved.saved) {
                window.x = Math.max(area.x, Math.min(Number(saved.x || area.x), area.x + Math.max(0, area.width - window.width)))
                window.y = Math.max(area.y, Math.min(Number(saved.y || area.y), area.y + Math.max(0, contentHeight - window.height)))
            } else {
                window.x = wide ? area.x + Math.max(4, Math.floor((area.width - window.width) / 2)) : area.x + area.width - window.width
                window.y = wide ? Math.max(area.y, area.y + area.height - window.height - frameAllowance) : area.y + 16
            }
        }
        mainApplyingGeometry = false
        mainRestoringLayout = false
        recordMainProgGeometry()
        if (mainSizeMode === "fit")
            mainFitTimer.restart()
    }

    function enableAutoFit() {
        mainSizeMode = "fit"
        recordMainProgGeometry()
        fitMainContent()
        mainFitTimer.restart()
        mainLayoutDirty = true
        saveMainLayout()
    }

    onWidthChanged: {
        if (!mainApplyingGeometry && !mainRestoringLayout && Math.abs(Math.round(width) - mainLastProgW) >= 2) {
            mainLastProgW = Math.round(width)
            if (mainSizeMode === "fit") {
                if (mainLastProgH > 0 && Math.abs(Math.round(height) - mainLastProgH) >= 2) {
                    mainSizeMode = "manual"
                    mainFitTimer.stop()
                } else {
                    requestMainFit()
                }
            }
            scheduleMainLayoutSave()
        }
    }
    onHeightChanged: {
        if (!mainApplyingGeometry && !mainRestoringLayout && Math.abs(Math.round(height) - mainLastProgH) >= 2) {
            mainSizeMode = "manual"
            mainFitTimer.stop()
            scheduleMainLayoutSave()
        }
    }
    onXChanged: {
        if (!mainApplyingGeometry && !mainRestoringLayout && Math.round(x) !== mainLastProgX)
            scheduleMainLayoutSave()
    }
    onYChanged: {
        if (!mainApplyingGeometry && !mainRestoringLayout && Math.round(y) !== mainLastProgY)
            scheduleMainLayoutSave()
    }

    Component.onCompleted: {
        placeSplitLayout(false)
        Qt.callLater(window.applyAlwaysOnTop)
    }
    onVisibleChanged: {
        if (visible)
            Qt.callLater(window.applyAlwaysOnTop)
    }
    onIsAlwaysOnTopChanged: window.applyAlwaysOnTop()

    function certificateIsTrusted() {
        var state = String(viewModel.certificateState || "").toLowerCase()
        return ["trusted", "ready", "installed", "already_trusted"].indexOf(state) >= 0
    }

    function startAssistant() {
        if (certificateIsTrusted()) {
            viewModel.request_start()
        } else {
            consent.open()
            consent.forceActiveFocus()
        }
    }

    function showFloatingWindow() {
        floatingCloseInProgress = false
        floatingWindow.allowClose = false
        window.hide()
        viewModel.set_floating(true)
    }

    function closeFloatingWindow() {
        if (floatingCloseInProgress) {
            floatingWindow.hide()
            return
        }
        floatingCloseInProgress = true
        floatingWindow.stopLayoutSave()
        floatingWindow.closeMenu()
        if (floatingWindow.visible)
            floatingWindow.hide()
        if (viewModel.floatingVisible)
            viewModel.set_floating(false)
        if (!mainCloseRequested) {
            window.show()
            window.raise()
            window.requestActivate()
        }
        floatingCloseInProgress = false
    }

    function exitApplication() {
        mainCloseRequested = true
        floatingWindow.allowClose = true
        closeFloatingWindow()
        floatingWindow.close()
        window.close()
        Qt.quit()
    }

    onClosing: {
        mainCloseRequested = true
        floatingWindow.allowClose = true
        mainFitTimer.stop()
        mainLayoutSaveTimer.stop()
        saveMainLayout()
        floatingWindow.stopLayoutSave()
        if (floatingWindow.visible)
            floatingWindow.hide()
        if (viewModel.floatingVisible)
            viewModel.set_floating(false)
        floatingWindow.close()
    }

    function applySplitChoice(layout) {
        viewModel.set_split_layout(layout)
        window.placeSplitLayout(true)
        window.mainLayoutDirty = true
        window.saveMainLayout()
    }

    header: Rectangle {
        id: mainHeader
        readonly property bool compactHeader: !!viewModel.boardAvailable && window.height < 460 && window.mainSizeMode !== "fit"
        readonly property var winStatsData: viewModel.winStats || ({})
        readonly property var winStatsSession: winStatsData.session || ({})
        readonly property var winStatsTotal: winStatsData.total || ({})
        height: compactHeader ? 32 : 42
        color: Theme.panelElevated
        border.width: 0

        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            height: 1
            color: Theme.line
        }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: mainHeader.compactHeader ? 8 : 11
            anchors.rightMargin: mainHeader.compactHeader ? 6 : 9
            spacing: mainHeader.compactHeader ? 4 : 6

            // Brand emblem + title + inline session win-stats capsule
            RowLayout {
                spacing: 6
                Layout.fillWidth: true
                Rectangle {
                    implicitWidth: mainHeader.compactHeader ? 18 : 22
                    implicitHeight: mainHeader.compactHeader ? 18 : 22
                    radius: Theme.radiusSm
                    color: Theme.accentSoft
                    border.width: 1
                    border.color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.45)
                    Text {
                        anchors.centerIn: parent
                        text: "策"
                        color: Theme.accent
                        font.family: Theme.family
                        font.pixelSize: mainHeader.compactHeader ? 10 : 11
                        font.bold: true
                    }
                }
                Text {
                    text: "掼策"
                    color: Theme.ink
                    font.family: Theme.family
                    font.pixelSize: mainHeader.compactHeader ? 13 : 16
                    font.weight: Font.DemiBold
                }
                Badge {
                    visible: window.width >= 530 && !winStatsMiniBar.visible
                    readonly property bool ready: viewModel.modelState === "loaded" || viewModel.modelState === "ready"
                    readonly property bool failed: ["error", "timeout", "unavailable"].includes(viewModel.modelState)
                    text: ready ? "就绪" : failed ? "异常" : viewModel.modelState === "loading" ? "加载中" : "待加载"
                    tone: ready ? "success" : failed ? "danger" : "neutral"
                }

                // Inline compact win-stats capsule (replaces full-width bottom bar!)
                Rectangle {
                    id: winStatsMiniBar
                    objectName: "winStatsMiniBar"
                    visible: viewModel.page === "assistant" && !viewModel.demoMode && (viewModel.winStatsSummary || "") !== ""
                    Layout.fillWidth: true
                    Layout.minimumWidth: 60
                    Layout.maximumWidth: 268
                    implicitHeight: mainHeader.compactHeader ? 20 : 26
                    radius: Theme.radiusPill
                    color: winStatsBtn.hovered ? Theme.surfaceHover : Theme.inset
                    border.width: 1
                    border.color: Theme.lineSubtle

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 9
                        anchors.rightMargin: 7
                        spacing: 3

                        Text {
                            id: winStatsQuick
                            objectName: "winStatsQuickText"
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: viewModel.winStatsSummary || ""
                            color: Number(mainHeader.winStatsTotal.games || 0) > 0 ? Theme.ink : Theme.muted
                            font.family: Theme.family
                            font.pixelSize: mainHeader.compactHeader ? 11 : 12
                            font.weight: Number(mainHeader.winStatsSession.games || 0) > 0 ? Font.DemiBold : Font.Normal
                            textFormat: Text.PlainText
                            verticalAlignment: Text.AlignVCenter
                            elide: Text.ElideRight
                        }

                        Text {
                            text: "›"
                            color: Theme.accent
                            font.family: Theme.family
                            font.pixelSize: 13
                            font.bold: true
                        }
                    }

                    Button {
                        id: winStatsBtn
                        objectName: "winStatsDetailsButton"
                        anchors.fill: parent
                        hoverEnabled: true
                        focusPolicy: Qt.NoFocus
                        Accessible.role: Accessible.Button
                        Accessible.name: "查看战绩分析：" + (viewModel.winStatsSummary || "")
                        background: Item {}
                        contentItem: Item {}
                        ToolTip.visible: hovered
                        ToolTip.text: (viewModel.winStatsSummary || "") + "（点击查看详细战绩）"
                        onClicked: viewModel.navigate("stats")
                    }
                }

                Item { visible: !winStatsMiniBar.visible; Layout.fillWidth: true }
            }

            // Segmented capsule navigation with direct QObject nav buttons
            Rectangle {
                implicitHeight: mainHeader.compactHeader ? 24 : 30
                implicitWidth: navRow.implicitWidth + 6
                radius: Theme.radiusMd
                color: Theme.inset
                border.width: 1
                border.color: Theme.lineSubtle

                RowLayout {
                    id: navRow
                    anchors.fill: parent
                    anchors.margins: 2
                    spacing: 2

                    component NavTab: Button {
                        id: tabBtn
                        property string targetPage: ""
                        readonly property bool isActive: viewModel.page === targetPage
                        Layout.fillHeight: true
                        implicitWidth: mainHeader.compactHeader || window.width < 460 ? 40 : 50
                        padding: 0
                        topPadding: 0
                        bottomPadding: tabBtn.isActive ? 2 : 0
                        leftPadding: 0
                        rightPadding: 0
                        focusPolicy: Qt.StrongFocus
                        hoverEnabled: true
                        Accessible.role: Accessible.Button
                        Accessible.name: text
                        onClicked: viewModel.navigate(targetPage)
                        contentItem: Text {
                            text: tabBtn.text
                            font.family: Theme.family
                            font.pixelSize: mainHeader.compactHeader ? 11 : 13
                            font.weight: tabBtn.isActive ? Font.DemiBold : Font.Normal
                            color: tabBtn.isActive ? Theme.ink : (tabBtn.hovered ? Theme.ink : Theme.muted)
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        background: Rectangle {
                            radius: Theme.radiusSm
                            color: tabBtn.isActive
                                ? (Theme.dark ? "#243242" : "#FFFFFF")
                                : (tabBtn.hovered ? Theme.surfaceHover : "transparent")
                            border.width: tabBtn.isActive ? 1 : 0
                            border.color: Theme.line
                            Behavior on color { ColorAnimation { duration: 110 } }

                            Rectangle {
                                visible: tabBtn.isActive
                                width: Math.min(16, Math.max(10, parent.width - 18))
                                height: 2
                                radius: 1
                                anchors.horizontalCenter: parent.horizontalCenter
                                anchors.bottom: parent.bottom
                                anchors.bottomMargin: 1
                                color: Theme.accent
                            }
                        }
                    }

                    NavTab { objectName: "navAssistantButton"; text: "助手"; targetPage: "assistant" }
                    NavTab { objectName: "navStatsButton"; text: "战绩"; targetPage: "stats" }
                    NavTab { objectName: "navSettingsButton"; text: "设置"; targetPage: "settings" }
                    NavTab { objectName: "navDiagnosticsButton"; text: "诊断"; targetPage: "diagnostics" }
                }
            }

            // Pin always-on-top button (keeps Guance visible above Daguandan without stealing focus via HWND rebuild)
            Button {
                id: alwaysOnTopButton
                objectName: "alwaysOnTopButton"
                implicitHeight: mainHeader.compactHeader ? 24 : 30
                implicitWidth: pinRow.implicitWidth + (mainHeader.compactHeader ? 10 : 12)
                focusPolicy: Qt.StrongFocus
                hoverEnabled: true
                checkable: true
                checked: window.isAlwaysOnTop
                Accessible.role: Accessible.Button
                Accessible.name: window.isAlwaysOnTop ? "取消窗口置顶" : "窗口置顶"
                onClicked: {
                    if (viewModel && typeof viewModel.set_always_on_top === "function")
                        viewModel.set_always_on_top(!window.isAlwaysOnTop)
                }
                contentItem: RowLayout {
                    id: pinRow
                    spacing: 4
                    Rectangle {
                        width: 6
                        height: 6
                        radius: 3
                        color: window.isAlwaysOnTop ? Theme.accent : Theme.faint
                        Behavior on color { ColorAnimation { duration: 120 } }
                    }
                    Text {
                        text: window.isAlwaysOnTop ? "已置顶" : "置顶"
                        font.family: Theme.family
                        font.pixelSize: mainHeader.compactHeader ? 10 : 12
                        font.weight: window.isAlwaysOnTop ? Font.DemiBold : Font.Normal
                        color: window.isAlwaysOnTop ? Theme.accent : (alwaysOnTopButton.hovered ? Theme.ink : Theme.muted)
                        verticalAlignment: Text.AlignVCenter
                    }
                }
                background: Rectangle {
                    radius: Theme.radiusSm
                    color: window.isAlwaysOnTop ? Theme.accentSoft
                         : (alwaysOnTopButton.hovered ? Theme.surfaceHover : Theme.inset)
                    border.width: 1
                    border.color: window.isAlwaysOnTop
                        ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.65)
                        : (alwaysOnTopButton.hovered ? Theme.line : Theme.lineSubtle)
                    Behavior on color { ColorAnimation { duration: 120 } }
                }
                ToolTip.visible: hovered
                ToolTip.text: window.isAlwaysOnTop
                    ? "已置顶：点击大掼蛋不会被遮盖（建议配合「⋯ → 贴靠大掼蛋旁」避免重叠）"
                    : "点击开启窗口置顶，防止点击大掼蛋时遮盖掼策"
            }

            // Consolidated overflow menu ("⋯") for low-frequency layout & theme utilities
            ToolButton {
                id: moreToolsButton
                objectName: "splitLayoutButton"
                implicitWidth: mainHeader.compactHeader ? 24 : 30
                implicitHeight: mainHeader.compactHeader ? 24 : 30
                Accessible.name: "更多选项与窗口分屏"
                hoverEnabled: true
                text: "⋯"
                contentItem: Text {
                    text: "⋯"
                    color: moreToolsButton.hovered ? Theme.ink : Theme.muted
                    font.family: Theme.family
                    font.pixelSize: 16
                    font.bold: true
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
                background: Rectangle {
                    radius: Theme.radiusSm
                    color: moreToolsButton.hovered ? Theme.surfaceHover : "transparent"
                    border.width: moreToolsButton.hovered ? 1 : 0
                    border.color: Theme.line
                }
                ToolTip.visible: hovered
                ToolTip.text: "窗口分屏与外观设置"
                onClicked: moreToolsMenu.open()

                Menu {
                    id: moreToolsMenu
                    y: moreToolsButton.height + 2
                    MenuItem {
                        objectName: "snapBesideGameMenuItem"
                        text: "贴靠大掼蛋旁（不遮挡）"
                        onTriggered: window.snapBesideGame()
                    }
                    MenuSeparator {}
                    MenuItem {
                        objectName: "sideSplitMenuItem"
                        text: "左右分屏（贴靠右侧）"
                        checkable: true
                        checked: viewModel.splitLayout !== "stacked"
                        onTriggered: window.applySplitChoice("side")
                    }
                    MenuItem {
                        objectName: "stackedSplitMenuItem"
                        text: "上下分屏（贴靠底部）"
                        checkable: true
                        checked: viewModel.splitLayout === "stacked"
                        onTriggered: window.applySplitChoice("stacked")
                    }
                    MenuItem {
                        objectName: "autoFitMenuItem"
                        text: "自动伸缩适应内容高度"
                        checkable: true
                        checked: window.mainSizeMode === "fit"
                        onTriggered: {
                            if (window.mainSizeMode === "fit") {
                                window.mainSizeMode = "manual"
                                window.mainFitTimer.stop()
                                window.recordMainProgGeometry()
                                window.mainLayoutDirty = true
                                window.saveMainLayout()
                            } else {
                                window.enableAutoFit()
                            }
                            checked = Qt.binding(function() { return window.mainSizeMode === "fit" })
                        }
                    }
                    MenuSeparator {}
                    MenuItem {
                        objectName: "themeQuickToggleButton"
                        text: Theme.dark ? "切换为浅色主题" : "切换为深色主题"
                        onTriggered: viewModel.set_theme(Theme.dark ? "light" : "dark")
                    }
                }
            }
        }
    }

    StackLayout {
        id: stack
        anchors.fill: parent
        anchors.margins: Math.max(5, Math.min(12, Math.floor(width / 52)))
        anchors.topMargin: mainHeader.compactHeader ? 2 : 5
        anchors.bottomMargin: mainHeader.compactHeader ? 2 : 5
        currentIndex: viewModel.page === "stats" ? 1 : viewModel.page === "settings" ? 2 : viewModel.page === "diagnostics" ? 3 : 0
        AssistantPage {
            id: assistantPage
            onStartClicked: window.startAssistant()
            onFloatingRequested: window.showFloatingWindow()
            onSplitRequested: function(layout) { window.applySplitChoice(layout) }
            onAutoFitRequested: window.enableAutoFit()
            onDesiredContentHeightChanged: window.requestMainFit()
        }
        StatsPage {
            id: statsPage
            onDesiredContentHeightChanged: window.requestMainFit()
        }
        SettingsPage {}
        DiagnosticsPage {}
    }

    Connections {
        target: viewModel
        ignoreUnknownSignals: true
        function onPageChanged() { window.requestMainFit() }
        function onBoardAvailableChanged() { window.requestMainFit() }
    }

    ConsentDialog {
        id: consent
        onConsentCancelled: {
            if (viewModel && viewModel.autoplay && typeof viewModel.autoplay.cancel_pending_arm === "function")
                viewModel.autoplay.cancel_pending_arm()
        }
    }

    // Non-blocking transient feedback toast for window snap actions
    Rectangle {
        id: snapToast
        objectName: "windowSnapToast"
        visible: window.snapToastText !== ""
        z: 99
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 12
        width: Math.min(parent.width - 24, snapToastLabel.implicitWidth + 24)
        height: snapToastLabel.implicitHeight + 14
        radius: Theme.radiusMd
        color: window.snapToastError ? Theme.amberSoft : Theme.panelElevated
        border.width: 1
        border.color: window.snapToastError ? Theme.amber : Theme.accent
        Text {
            id: snapToastLabel
            anchors.centerIn: parent
            width: parent.width - 20
            text: window.snapToastText
            color: window.snapToastError ? Theme.amber : Theme.ink
            font.family: Theme.family
            font.pixelSize: 11
            font.weight: Font.Medium
            wrapMode: Text.WordWrap
            horizontalAlignment: Text.AlignHCenter
            textFormat: Text.PlainText
        }
    }

    Connections {
        target: viewModel
        function onFloatingVisibleChanged() {
            if (viewModel.floatingVisible) {
                if (window.floatingCloseInProgress)
                    return
                floatingWindow.allowClose = false
                window.hide()
                floatingWindow.show()
                floatingWindow.applySavedLayout(viewModel.floatingLayout)
                floatingWindow.raise()
                floatingWindow.requestActivate()
            } else {
                window.closeFloatingWindow()
            }
        }
    }

    Connections {
        target: viewModel
        function onFloatingLayoutChanged() {
            if (floatingWindow.visible && !window.floatingCloseInProgress && !floatingWindow.restoringLayout && !floatingWindow.savingLayout)
                floatingWindow.applySavedLayout(viewModel.floatingLayout)
        }
        function onScreenWorkAreaChanged() { floatingWindow.requestFit(false) }
    }

    FloatingAdviceWindow {
        id: floatingWindow
        mainWindow: window
        onRequestCloseFloating: window.closeFloatingWindow()
        onRequestExitApp: window.exitApplication()
    }
}
