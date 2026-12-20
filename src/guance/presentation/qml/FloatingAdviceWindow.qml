import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Window
import Guance.Presentation 1.0
import "."

FloatingWindow {
    id: floatingWindow
    objectName: "floatingAdviceWindow"
    required property Window mainWindow
    signal requestCloseFloating()
    signal requestExitApp()

    visible: false
    width: 560
    height: 460
    minimumWidth: 320
    minimumHeight: 240
    flags: Qt.Tool | Qt.WindowStaysOnTopHint | Qt.WindowTitleHint | Qt.WindowCloseButtonHint
    title: "掼策 · 悬浮助手"
    color: "transparent"

    property string dockMode: "right"
    property bool applyingGeometry: false
    property bool restoringLayout: false
    property bool savingLayout: false
    property bool layoutDirty: false
    property bool allowFitShrink: false
    property int lastProgrammaticWidth: -1
    property int lastProgrammaticHeight: -1
    property int lastProgrammaticX: -2147483648
    property int lastProgrammaticY: -2147483648
    readonly property int contentFitHeight: Math.ceil(
        floatingContent.implicitHeight + floatingHeader.height
        + (floatingCounter.visible ? floatingCounter.implicitHeight + 8 : 0) + 34
    )

    function closeMenu() {
        dockMenu.close()
    }

    Timer {
        id: layoutSaveTimer
        objectName: "floatingLayoutSaveTimer"
        interval: 120
        repeat: false
        onTriggered: floatingWindow.saveLayout()
    }

    Timer {
        id: fitTimer
        objectName: "floatingFitTimer"
        interval: 40
        onTriggered: floatingWindow.fitContent()
    }

    function workArea() {
        var area = typeof viewModel.screen_work_area === "function"
            ? viewModel.screen_work_area(floatingWindow)
            : null
        if (!area || Number(area.width) <= 0 || Number(area.height) <= 0)
            return {
                x: Number(mainWindow ? mainWindow.x : 0),
                y: Number(mainWindow ? mainWindow.y : 0),
                width: Math.max(minimumWidth, Number(mainWindow ? mainWindow.width : 560)),
                height: Math.max(minimumHeight, Number(mainWindow ? mainWindow.height : 460))
            }
        return {x: Number(area.x || 0), y: Number(area.y || 0), width: Number(area.width), height: Number(area.height)}
    }

    function recordProgrammaticGeometry() {
        lastProgrammaticWidth = Math.round(width)
        lastProgrammaticHeight = Math.round(height)
        lastProgrammaticX = Math.round(x)
        lastProgrammaticY = Math.round(y)
    }

    function layoutSnapshot() {
        return {
            saved: true,
            mode: dockMode,
            sizeMode: sizeMode,
            x: Math.round(x),
            y: Math.round(y),
            width: Math.round(nativeWidth),
            height: Math.round(nativeHeight)
        }
    }

    function scheduleLayoutSave() {
        if (visible && !applyingGeometry && !restoringLayout && !(mainWindow && mainWindow.floatingCloseInProgress)) {
            layoutDirty = true
            layoutSaveTimer.restart()
        }
    }

    function saveLayout() {
        if (!layoutDirty) return
        savingLayout = true
        layoutDirty = false
        if (typeof viewModel.save_floating_layout === "function")
            viewModel.save_floating_layout(layoutSnapshot())
        savingLayout = false
    }

    function stopLayoutSave() {
        layoutSaveTimer.stop()
        fitTimer.stop()
        allowFitShrink = false
        saveLayout()
    }

    function requestFit(shrink) {
        if (!visible || (mainWindow && mainWindow.floatingCloseInProgress)) return
        allowFitShrink = allowFitShrink || shrink
        fitTimer.restart()
    }

    function fitContent() {
        if (!visible || (mainWindow && mainWindow.floatingCloseInProgress)) return
        clampToWorkArea()
        if (sizeMode === "fit") {
            var area = workArea()
            var desired = Math.max(minimumHeight, contentFitHeight)
            applyingGeometry = true
            height = Math.min(area.height, allowFitShrink ? desired : Math.max(height, desired))
            positionDock(area)
            applyingGeometry = false
            clampToWorkArea()
        }
        allowFitShrink = false
        recordProgrammaticGeometry()
        scheduleLayoutSave()
    }

    function applySavedLayout(layout) {
        restoringLayout = true
        applyingGeometry = true
        layout = layout || {}
        minimumWidth = 1
        minimumHeight = 1
        dockMode = ["right", "left", "top", "bottom", "free"].indexOf(String(layout.mode)) >= 0 ? String(layout.mode) : "right"
        sizeMode = layout.sizeMode === "fit" || !layout.saved ? "fit" : "manual"
        width = Number(layout.saved ? layout.width : 560)
        height = Number(layout.saved ? layout.height : 260)
        x = Number(layout.saved ? layout.x : (mainWindow ? mainWindow.x : 0))
        y = Number(layout.saved ? layout.y : (mainWindow ? mainWindow.y : 0))
        if (!layout.saved) positionDock(workArea())
        applyingGeometry = false
        clampToWorkArea()
        restoringLayout = false
        recordProgrammaticGeometry()
        requestFit(!layout.saved)
    }

    function clampToWorkArea() {
        var area = workArea()
        var areaWidth = Math.max(1, Number(area.width))
        var areaHeight = Math.max(1, Number(area.height))
        var wasApplying = applyingGeometry
        applyingGeometry = true
        minimumWidth = Math.min(400, areaWidth)
        minimumHeight = Math.min(Math.max(200, floatingHeader.height + (floatingCounter.visible ? floatingCounter.implicitHeight : 0) + 40), areaHeight)
        width = Math.min(Math.max(width, minimumWidth), areaWidth)
        height = Math.min(Math.max(height, minimumHeight), areaHeight)
        x = Math.max(area.x, Math.min(x, area.x + Math.max(0, areaWidth - width)))
        y = Math.max(area.y, Math.min(y, area.y + Math.max(0, areaHeight - height)))
        applyingGeometry = wasApplying
    }

    function positionDock(area) {
        if (dockMode === "right" || dockMode === "left") {
            y = area.y
            x = dockMode === "right" ? area.x + area.width - width : area.x
        } else if (dockMode === "top" || dockMode === "bottom") {
            x = area.x + Math.floor((area.width - width) / 2)
            y = dockMode === "bottom" ? area.y + area.height - height : area.y
        }
    }

    function dock(mode, save) {
        dockMode = mode
        clampToWorkArea()
        applyingGeometry = true
        positionDock(workArea())
        applyingGeometry = false
        clampToWorkArea()
        recordProgrammaticGeometry()
        if (save !== false) scheduleLayoutSave()
    }

    function resetDock() {
        dockMode = "right"
        autoFit()
    }

    function autoFit() {
        applyingGeometry = true
        sizeMode = "fit"
        width = 560
        applyingGeometry = false
        clampToWorkArea()
        recordProgrammaticGeometry()
        requestFit(true)
    }

    function manualResize() {
        if (applyingGeometry || restoringLayout || !visible) return
        if (Math.round(width) === lastProgrammaticWidth && Math.round(height) === lastProgrammaticHeight) return
        sizeMode = "manual"
        allowFitShrink = false
        clampToWorkArea()
        recordProgrammaticGeometry()
        scheduleLayoutSave()
    }

    function moved() {
        if (applyingGeometry || restoringLayout || !visible) return
        if (Math.round(x) === lastProgrammaticX && Math.round(y) === lastProgrammaticY) return
        dockMode = "free"
        scheduleLayoutSave()
        requestFit(false)
    }

    onWidthChanged: manualResize()
    onHeightChanged: manualResize()
    onXChanged: moved()
    onYChanged: moved()
    onScreenChanged: requestFit(false)
    onContentFitHeightChanged: requestFit(false)
    Component.onCompleted: applySavedLayout(viewModel ? viewModel.floatingLayout : ({}))
    onCloseRequested: floatingWindow.requestCloseFloating()

    Rectangle {
        anchors.fill: parent
        radius: 0
        color: Theme.canvas
        border.width: 1
        border.color: Theme.line

        Rectangle {
            id: floatingHeader
            objectName: "floatingHeader"
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            height: 40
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
                anchors.leftMargin: 12
                anchors.rightMargin: 8
                spacing: 6

                Rectangle {
                    width: 8; height: 8; radius: 4
                    color: viewModel.myTurn ? Theme.accent : Theme.muted
                }
                Text {
                    text: "掼策 HUD"
                    color: Theme.ink
                    font.family: Theme.family
                    font.pixelSize: 14
                    font.weight: Font.DemiBold
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                }
                Badge {
                    objectName: "floatingStatusBadge"
                    text: (viewModel && viewModel.statusLabel) ? viewModel.statusLabel : "等待牌局"
                    tone: (viewModel && (viewModel.statusTone === "danger" || viewModel.statusTone === "warning"))
                        ? viewModel.statusTone
                        : (viewModel.myTurn ? "success" : "info")
                }
                ToolButton {
                    objectName: "floatingMenuButton"
                    text: "⋯"
                    implicitWidth: 30
                    implicitHeight: 28
                    font.pixelSize: 17
                    contentItem: Text { text: parent.text; font: parent.font; color: Theme.muted; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                    background: Rectangle { radius: Theme.radiusSm; color: parent.hovered ? Theme.surfaceHover : "transparent" }
                    onClicked: dockMenu.open()
                    ToolTip.visible: hovered
                    ToolTip.text: "窗口布局"
                }
                ToolButton {
                    id: floatingCloseButton
                    objectName: "floatingCloseButton"
                    text: "×"
                    Layout.preferredWidth: 30
                    Layout.preferredHeight: 28
                    font.pixelSize: 20
                    Accessible.name: "关闭悬浮窗"
                    contentItem: Text { text: floatingCloseButton.text; font: floatingCloseButton.font; color: Theme.ink; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                    background: Rectangle { radius: Theme.radiusSm; color: floatingCloseButton.hovered ? Theme.dangerSoft : "transparent" }
                    onClicked: floatingWindow.requestCloseFloating()
                    ToolTip.visible: hovered
                    ToolTip.text: "关闭悬浮窗"
                }
                Menu {
                    id: dockMenu
                    MenuItem { objectName: "dockRightMenuItem"; text: "停靠右侧"; onTriggered: floatingWindow.dock("right") }
                    MenuItem { objectName: "dockLeftMenuItem"; text: "停靠左侧"; onTriggered: floatingWindow.dock("left") }
                    MenuItem { objectName: "dockTopMenuItem"; text: "停靠顶部"; onTriggered: floatingWindow.dock("top") }
                    MenuItem { objectName: "dockBottomMenuItem"; text: "停靠底部"; onTriggered: floatingWindow.dock("bottom") }
                    MenuItem { objectName: "dockFreeMenuItem"; text: "自由浮动"; onTriggered: floatingWindow.dock("free") }
                    MenuSeparator {}
                    MenuItem {
                        objectName: "floatingAutoFitMenuItem"
                        text: "适应内容"
                        checkable: true
                        checked: floatingWindow.sizeMode === "fit"
                        onTriggered: {
                            floatingWindow.autoFit()
                            checked = Qt.binding(function() { return floatingWindow.sizeMode === "fit" })
                        }
                    }
                    MenuItem { objectName: "dockResetMenuItem"; text: "恢复右侧默认"; onTriggered: floatingWindow.resetDock() }
                    Menu {
                        id: confirmSeatMenu
                        objectName: "confirmSeatMenu"
                        title: "确认首家"
                        visible: !!(viewModel && viewModel.tableAvailable && !viewModel.seatConfirmed)
                        enabled: visible
                        MenuItem { objectName: "confirmSeatSelfMenuItem"; text: "首家是我"; onTriggered: viewModel.request_confirm_seat("self") }
                        MenuItem { objectName: "confirmSeatLeftMenuItem"; text: "首家是左家"; onTriggered: viewModel.request_confirm_seat("left") }
                        MenuItem { objectName: "confirmSeatPartnerMenuItem"; text: "首家是对家"; onTriggered: viewModel.request_confirm_seat("partner") }
                        MenuItem { objectName: "confirmSeatRightMenuItem"; text: "首家是右家"; onTriggered: viewModel.request_confirm_seat("right") }
                    }
                    MenuSeparator {}
                    MenuItem { objectName: "exitApplicationMenuItem"; text: "退出应用"; onTriggered: floatingWindow.requestExitApp() }
                }
            }
        }

        ScrollView {
            id: floatingScroll
            objectName: "floatingMiddleScroll"
            anchors.top: floatingHeader.bottom
            anchors.bottom: floatingCounter.visible ? floatingCounter.top : parent.bottom
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.leftMargin: 10
            anchors.rightMargin: 10
            anchors.topMargin: 8
            anchors.bottomMargin: 8
            clip: true
            contentWidth: availableWidth
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            ScrollBar.vertical.policy: ScrollBar.AsNeeded

            ColumnLayout {
                id: floatingContent
                objectName: "floatingMiddleContent"
                width: Math.max(0, floatingScroll.availableWidth - 10)
                spacing: 8

                Rectangle {
                    objectName: "floatingErrorBanner"
                    readonly property bool isAlert: !!(viewModel && (viewModel.statusTone === "danger" || viewModel.statusTone === "warning"))
                    visible: isAlert && !!((viewModel && viewModel.lastError) || "")
                    Layout.fillWidth: true
                    implicitHeight: floatingErrTxt.implicitHeight + 14
                    radius: Theme.radiusMd
                    color: Theme.toneSoft(viewModel ? viewModel.statusTone : "danger")
                    border.width: 1
                    border.color: Theme.toneColor(viewModel ? viewModel.statusTone : "danger")
                    Text {
                        id: floatingErrTxt
                        objectName: "floatingErrorText"
                        anchors.fill: parent
                        anchors.margins: 7
                        text: (viewModel && viewModel.lastError) ? viewModel.lastError : ""
                        color: Theme.toneColor(viewModel ? viewModel.statusTone : "danger")
                        font.family: Theme.family
                        font.pixelSize: 11
                        font.weight: Font.Medium
                        wrapMode: Text.WordWrap
                        lineHeight: 1.3
                    }
                }

                GridLayout {
                    objectName: "floatingGameMetrics"
                    visible: viewModel.boardAvailable
                    Layout.fillWidth: true
                    columns: width < 300 ? 1 : 3
                    columnSpacing: 6
                    rowSpacing: 6
                    Repeater {
                        model: [
                            {label: "级牌", value: String(viewModel.displayLevel), tone: "amber"},
                            {label: "轮次", value: "第 " + Math.max(1, viewModel.tableTrick) + " 轮", tone: "normal"},
                            {label: "行动", value: (viewModel.tableCurrentSeat !== undefined ? viewModel.tableCurrentSeat : viewModel.currentSeat) >= 0 ? (viewModel.myTurn ? "轮到你" : viewModel.turnLabel) : "待确认", tone: viewModel.myTurn ? "accent" : "normal"}
                        ]
                        Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: 40
                            radius: Theme.radiusMd
                            color: modelData.tone === "accent" ? Theme.accentSoft : (modelData.tone === "amber" ? Theme.amberSoft : Theme.panel)
                            border.color: modelData.tone === "accent" ? Theme.accent : (modelData.tone === "amber" ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.45) : Theme.line)
                            ColumnLayout {
                                anchors.fill: parent; anchors.margins: 5; spacing: 0
                                Text { text: modelData.label; color: Theme.muted; font.family: Theme.family; font.pixelSize: 9; Layout.fillWidth: true; horizontalAlignment: Text.AlignHCenter }
                                Text { text: modelData.value; color: modelData.tone === "accent" ? Theme.accent : (modelData.tone === "amber" ? Theme.amber : Theme.ink); font.family: Theme.family; font.pixelSize: 12; font.bold: true; Layout.fillWidth: true; horizontalAlignment: Text.AlignHCenter; elide: Text.ElideRight }
                            }
                        }
                    }
                }

                Rectangle {
                    id: floatingAdvicePanel
                    objectName: "floatingAdvicePanel"
                    visible: viewModel.boardAvailable
                    Layout.fillWidth: true
                    implicitHeight: floatingAdviceContent.implicitHeight + 18
                    radius: Theme.radiusLg
                    gradient: Gradient {
                        GradientStop { position: 0.0; color: viewModel.adviceVisible ? Theme.heroStart : Theme.panel }
                        GradientStop { position: 1.0; color: viewModel.adviceVisible ? Theme.heroEnd : Theme.panel }
                    }
                    border.width: 1
                    border.color: viewModel.adviceVisible ? Theme.heroBorder : Theme.line

                    ColumnLayout {
                        id: floatingAdviceContent
                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; anchors.margins: 10; spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: viewModel.adviceVisible && viewModel.adviceCandidates.length
                                    ? ("首选 · " + (viewModel.adviceCandidates[0].pass ? "建议过牌" : viewModel.adviceCandidates[0].kind))
                                    : "当前建议"
                                color: viewModel.adviceVisible ? Theme.heroInk : Theme.ink
                                font.family: Theme.family
                                font.pixelSize: 15
                                font.bold: true
                                Layout.fillWidth: true
                            }
                            Rectangle {
                                visible: viewModel.adviceVisible && viewModel.adviceCandidates.length && !!(viewModel.adviceCandidates[0].claimText)
                                implicitHeight: 20
                                implicitWidth: floatClaimTxt.implicitWidth + 12
                                radius: Theme.radiusPill
                                color: Theme.amberSoft
                                Text {
                                    id: floatClaimTxt
                                    anchors.centerIn: parent
                                    text: (viewModel.adviceCandidates.length && viewModel.adviceCandidates[0].claimText) || ""
                                    color: Theme.amber
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                    font.bold: true
                                }
                            }
                        }
                        Flow {
                            id: floatingRecommendationFlow
                            objectName: "floatingRecommendationFlow"
                            Layout.fillWidth: true
                            width: parent.width
                            spacing: 5
                            readonly property var primaryCards: viewModel.adviceVisible && viewModel.adviceCandidates.length && !viewModel.adviceCandidates[0].pass
                                ? viewModel.adviceCandidates[0].cards : []
                            readonly property int cardWidth: Math.max(36, Math.min(50, Math.floor((width + spacing) / Math.max(1, Math.min(primaryCards.length, 8)) - spacing)))
                            Repeater {
                                model: floatingRecommendationFlow.primaryCards
                                CardFace {
                                    required property var modelData
                                    cardData: modelData
                                    displayWidth: floatingRecommendationFlow.cardWidth
                                    displayHeight: Math.round(displayWidth * 1.36)
                                }
                            }
                            Text {
                                visible: viewModel.adviceVisible && viewModel.adviceCandidates.length && viewModel.adviceCandidates[0].pass
                                text: "建议过牌"
                                color: Theme.heroInk
                                font.family: Theme.family
                                font.pixelSize: 18
                                font.bold: true
                            }
                            Text {
                                visible: !viewModel.adviceVisible
                                text: (viewModel && (viewModel.statusTone === "danger" || viewModel.statusTone === "warning") && viewModel.adviceSubtitle)
                                    ? viewModel.adviceSubtitle
                                    : (viewModel.tableAvailable && !viewModel.seatConfirmed) ? "等待确认座位"
                                    : (!viewModel.myTurn ? "等待其他玩家行动" : "正在等待建议")
                                color: (viewModel && (viewModel.statusTone === "danger" || viewModel.statusTone === "warning"))
                                    ? Theme.toneColor(viewModel.statusTone) : Theme.muted
                                font.family: Theme.family
                                font.pixelSize: 12
                                wrapMode: Text.WordWrap
                                width: parent.width
                            }
                        }
                    }
                }

                Rectangle {
                    id: floatingPartnerHandPanel
                    objectName: "floatingPartnerHandPanel"
                    readonly property var partnerCards: (viewModel && viewModel.partnerHandCards) ? viewModel.partnerHandCards : []
                    readonly property var partnerMeta: (viewModel && viewModel.partnerHandMeta) ? viewModel.partnerHandMeta : ({})
                    visible: !!(viewModel && viewModel.boardAvailable && !viewModel.demoMode && partnerMeta && partnerMeta.visible)
                    Layout.fillWidth: true
                    implicitHeight: floatingPartnerContent.implicitHeight + 14
                    radius: Theme.radiusMd
                    color: Theme.panel
                    border.width: 1
                    border.color: (partnerMeta && partnerMeta.synced)
                        ? Qt.rgba(Theme.info.r, Theme.info.g, Theme.info.b, 0.55)
                        : Theme.line
                    ColumnLayout {
                        id: floatingPartnerContent
                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; anchors.margins: 8; spacing: 5
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 5
                            Rectangle {
                                width: 6; height: 6; radius: 3
                                color: (floatingPartnerHandPanel.partnerMeta && floatingPartnerHandPanel.partnerMeta.synced) ? Theme.info : Theme.faint
                            }
                            Text {
                                text: "队友手牌"
                                color: Theme.ink
                                font.family: Theme.family
                                font.pixelSize: 11
                                font.bold: true
                            }
                            Text {
                                visible: String((floatingPartnerHandPanel.partnerMeta && floatingPartnerHandPanel.partnerMeta.status_text) ? floatingPartnerHandPanel.partnerMeta.status_text : "") !== ""
                                text: String((floatingPartnerHandPanel.partnerMeta && floatingPartnerHandPanel.partnerMeta.status_text) ? floatingPartnerHandPanel.partnerMeta.status_text : "")
                                color: (floatingPartnerHandPanel.partnerMeta && floatingPartnerHandPanel.partnerMeta.synced) ? Theme.info : Theme.muted
                                font.family: Theme.family
                                font.pixelSize: 10
                                Layout.fillWidth: true
                                elide: Text.ElideRight
                            }
                            Item {
                                visible: String((floatingPartnerHandPanel.partnerMeta && floatingPartnerHandPanel.partnerMeta.status_text) ? floatingPartnerHandPanel.partnerMeta.status_text : "") === ""
                                Layout.fillWidth: true
                            }
                            Text {
                                text: Number((floatingPartnerHandPanel.partnerMeta && floatingPartnerHandPanel.partnerMeta.count !== undefined) ? floatingPartnerHandPanel.partnerMeta.count : floatingPartnerHandPanel.partnerCards.length) + " 张"
                                color: Theme.muted
                                font.family: Theme.family
                                font.pixelSize: 10
                            }
                        }
                        Text {
                            visible: floatingPartnerHandPanel.partnerCards.length === 0
                            text: (floatingPartnerHandPanel.partnerMeta && String(floatingPartnerHandPanel.partnerMeta.status || "") === "finished")
                                ? "队友已出完手牌"
                                : "等待队友同步手牌…"
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: 10
                        }
                        Item {
                            visible: floatingPartnerHandPanel.partnerCards.length > 0
                            Layout.fillWidth: true
                            implicitHeight: floatingPartnerFan.implicitHeight
                            Item {
                                id: floatingPartnerFan
                                objectName: "floatingPartnerHandFlow"
                                anchors.horizontalCenter: parent.horizontalCenter
                                readonly property var cards: floatingPartnerHandPanel.partnerCards
                                readonly property int cardW: 32
                                readonly property int cardH: 44
                                readonly property int availW: Math.max(cardW, floatingPartnerContent.width)
                                readonly property var fanMetrics: {
                                    const n = cards.length
                                    if (n <= 0) return {xs: [], exposed: [], totalWidth: cardW}
                                    if (n === 1) return {xs: [0], exposed: [cardW], totalWidth: cardW}
                                    const step = Math.max(8, Math.min(20, (availW - cardW) / (n - 1)))
                                    const xs = [0]
                                    for (let i = 1; i < n; ++i) xs.push(Math.round(i * step))
                                    const exposed = []
                                    for (let i = 0; i < n - 1; ++i) exposed.push(Math.max(9, xs[i + 1] - xs[i]))
                                    exposed.push(cardW)
                                    return {xs: xs, exposed: exposed, totalWidth: xs[n - 1] + cardW}
                                }
                                width: Math.min(availW, fanMetrics.totalWidth)
                                height: cardH
                                implicitWidth: width
                                implicitHeight: cardH
                                Repeater {
                                    model: Math.max(27, floatingPartnerFan.cards.length)
                                    CardFace {
                                        required property int index
                                        visible: index < floatingPartnerFan.cards.length
                                        x: visible && index < floatingPartnerFan.fanMetrics.xs.length ? floatingPartnerFan.fanMetrics.xs[index] : 0
                                        z: index
                                        overlapped: true
                                        suppressLiftTransform: true
                                        exposedWidth: visible && index < floatingPartnerFan.fanMetrics.exposed.length ? floatingPartnerFan.fanMetrics.exposed[index] : floatingPartnerFan.cardW
                                        cardData: visible
                                            ? floatingPartnerFan.cards[index]
                                            : ({rank: "", suit: "", red: false, wild: false, joker: false, label: "", code: -1})
                                        displayWidth: floatingPartnerFan.cardW
                                        displayHeight: floatingPartnerFan.cardH
                                    }
                                }
                            }
                        }
                    }
                }

                Rectangle {
                    visible: viewModel.boardAvailable
                    Layout.fillWidth: true
                    implicitHeight: floatingHandContent.implicitHeight + 14
                    radius: Theme.radiusMd
                    color: Theme.panel
                    border.color: Theme.line
                    ColumnLayout {
                        id: floatingHandContent
                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; anchors.margins: 8; spacing: 5
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "手牌"; color: Theme.ink; font.family: Theme.family; font.pixelSize: 11; font.bold: true; Layout.fillWidth: true }
                            Text { text: (viewModel.displayHandCards || []).length + " 张"; color: Theme.muted; font.family: Theme.family; font.pixelSize: 10 }
                        }
                        Flow {
                            objectName: "floatingHandFlow"
                            Layout.fillWidth: true
                            width: parent.width
                            spacing: 3
                            Repeater {
                                model: viewModel.displayHandCards
                                CardFace { required property var modelData; cardData: modelData; mini: true }
                            }
                        }
                    }
                }

                Rectangle {
                    visible: viewModel.boardAvailable && !!((viewModel && viewModel.multiplierSummary) || "")
                    Layout.fillWidth: true
                    implicitHeight: 26
                    radius: Theme.radiusSm
                    color: Theme.inset
                    border.color: Theme.lineSubtle
                    Text {
                        anchors.fill: parent
                        anchors.leftMargin: 8; anchors.rightMargin: 8
                        text: (viewModel && viewModel.multiplierSummary) ? viewModel.multiplierSummary : ""
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: 10
                        elide: Text.ElideRight
                        verticalAlignment: Text.AlignVCenter
                    }
                }

                Item {
                    id: floatingGameBoard
                    objectName: "floatingGameBoard"
                    visible: viewModel.boardAvailable
                    Layout.fillWidth: true
                    implicitHeight: floatingBoardContent.implicitHeight
                    ColumnLayout {
                        id: floatingBoardContent
                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; spacing: 4
                        Text {
                            text: viewModel.seatConfirmed
                                ? ((viewModel && viewModel.seatOrderLabel) ? viewModel.seatOrderLabel : "")
                                : "绝对座位顺序"
                            color: Theme.faint
                            font.family: Theme.family
                            font.pixelSize: 9
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                        }
                        SeatPlayRows {
                            objectName: "floatingRecentPlayGrid"
                            Layout.fillWidth: true
                            rows: viewModel.displaySeatRows
                            compact: true
                        }
                    }
                }
            }
        }

        Rectangle {
            visible: floatingCounter.visible
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: floatingCounter.top
            anchors.bottomMargin: 4
            height: 1
            color: Theme.line
        }

        CardCounter {
            id: floatingCounter
            visible: !!(viewModel && viewModel.tableAvailable)
            objectName: "floatingCardCounter"
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            anchors.margins: 10
            height: implicitHeight
            entries: viewModel.cardCounter
            unseenTotal: viewModel.counterPublicRemainingTotal
            compact: true
            showDuoToggle: !!(viewModel && !viewModel.demoMode && typeof viewModel.set_counter_exclude_partner === "function")
            duoModeEnabled: !!(viewModel && viewModel.counterExcludePartner)
            duoModeActive: !!(viewModel && viewModel.counterExcludingPartnerActive)
            onDuoToggleClicked: {
                if (viewModel && typeof viewModel.set_counter_exclude_partner === "function")
                    viewModel.set_counter_exclude_partner(!duoModeEnabled)
            }
        }
    }
}
