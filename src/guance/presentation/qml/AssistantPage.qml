import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic
import QtQuick.Window

Item {
    id: page
    objectName: "assistantPage"
    signal startClicked()
    signal floatingRequested()
    signal splitRequested(string layout)
    signal autoFitRequested()

    property int selectedVectorCandidate: 0
    property bool historyExpanded: false

    readonly property bool stackedWindow: viewModel.splitLayout === "stacked"
    readonly property bool tight: !viewModel.boardAvailable
        ? false
        : (stackedWindow
           ? (height < bodyFont.height * 34)
           : ((Window.window && Window.window.mainSizeMode === "fit")
              ? false
              : (height < bodyFont.height * (width < 480 ? 41 : 36))))
    readonly property int spacingUnit: Math.max(tight ? 2 : 5, Math.min(6, Math.floor(Math.min(width / 80, height / 84))))
    readonly property int panelPadding: tight ? 3 : (height >= 720 && !showPartnerHand ? 9 : 7)
    readonly property int desiredContentHeight: Math.ceil(
        header.implicitHeight + (!viewModel.boardAvailable ? 12 : (tight ? 2 : spacingUnit)) + content.implicitHeight
    )
    readonly property bool hasHand: (viewModel.displayHandCards || []).length > 0
    readonly property var peerSyncData: (viewModel && viewModel.peerSync) ? viewModel.peerSync : ({})
    readonly property var bladeHealthData: (viewModel && viewModel.bladeHealth) ? viewModel.bladeHealth : ({})
    readonly property string bladeHealthSeverity: String((bladeHealthData && bladeHealthData.severity) ? bladeHealthData.severity : "ok")
    readonly property int bladeHealthAlertSeq: Number((bladeHealthData && bladeHealthData.alert_seq) ? bladeHealthData.alert_seq : 0)
    property int dismissedBladeAlertSeq: -1
    readonly property bool showBladeHealthChip: !!(viewModel && !viewModel.demoMode && (
        (bladeHealthData && bladeHealthData.active) || isDualModelActive
    ))
    readonly property bool showBladeHealthBanner: showBladeHealthChip
        && !!(bladeHealthData && bladeHealthData.banner_visible)
        && (bladeHealthSeverity === "critical" || dismissedBladeAlertSeq !== bladeHealthAlertSeq)
    readonly property var partnerHandCards: (viewModel && viewModel.partnerHandCards) ? viewModel.partnerHandCards : []
    readonly property var partnerHandMeta: (viewModel && viewModel.partnerHandMeta) ? viewModel.partnerHandMeta : ({})
    readonly property bool showPartnerHand: !!(viewModel && viewModel.boardAvailable && !viewModel.demoMode && partnerHandMeta && partnerHandMeta.visible)
    readonly property bool isDualModelActive: {
        const meta = (viewModel && viewModel.modelMetadata) ? viewModel.modelMetadata : ({})
        const contract = String(meta.runtime_contract || "")
        return contract === "danks.v5.dual_shared_blade.v1"
            || contract === "danks.v5.dual_native_s1.v1"
    }
    readonly property bool showPeerSyncChip: !!(viewModel && !viewModel.demoMode && (
        (peerSyncData && (peerSyncData.configured || String(peerSyncData.last_error || "") !== ""))
        || isDualModelActive
    ))
    readonly property string peerSyncRoomChoice: {
        const raw = String((peerSyncData && peerSyncData.room_choice) ? peerSyncData.room_choice : "1").trim()
        return raw !== "" ? raw : "1"
    }
    readonly property string peerSyncRoomLabel: {
        const lbl = String((peerSyncData && peerSyncData.room_label) ? peerSyncData.room_label : "").trim()
        if (lbl !== "") return lbl
        if (peerSyncRoomChoice === "off") return "单机"
        return /^\d+$/.test(peerSyncRoomChoice) ? (peerSyncRoomChoice + "房") : peerSyncRoomChoice.slice(0, 12)
    }
    readonly property bool showPeerSyncConflictBanner: showPeerSyncChip
        && !!(peerSyncData && peerSyncData.configured)
        && String(peerSyncData.state || "") === "conflict"
    property bool conflictCustomRoomOpen: false
    onShowPeerSyncConflictBannerChanged: {
        if (!showPeerSyncConflictBanner)
            conflictCustomRoomOpen = false
    }
    function selectPeerSyncRoom(roomCode) {
        const target = String(roomCode || "").trim()
        if (target === "")
            return
        if (viewModel && typeof viewModel.request_peer_sync_room === "function")
            viewModel.request_peer_sync_room(target)
    }
    function peerSyncConflictPeerNames() {
        const list = (peerSyncData && peerSyncData.active_peers) ? peerSyncData.active_peers : []
        if (!list || list.length === 0)
            return ""
        const names = []
        for (let i = 0; i < list.length && names.length < 4; i++) {
            const item = list[i]
            if (!item) continue
            const nm = String(item.device_name || item.short_id || "").trim()
            if (nm !== "") names.push(nm)
        }
        return names.join("、") + (list.length > 4 ? " 等" : "")
    }
    readonly property var rematchSession: viewModel.rematch || null
    readonly property var rematchInfo: rematchSession ? rematchSession.snapshot : ({})
    readonly property bool canStopRematch: !!rematchSession && rematchInfo.enabled === true
    readonly property bool showRematchHeader: !!rematchSession && (
        canStopRematch
        || Number(rematchInfo.reserved || 0) > 0
        || Number(rematchInfo.confirmed || 0) > 0
    )
    readonly property var autoplaySession: viewModel.autoplay || null
    readonly property var autoplayInfo: autoplaySession ? autoplaySession.snapshot : ({})
    readonly property bool autoplayEnabled: !!autoplaySession && autoplayInfo.enabled === true
    readonly property var winStatsData: viewModel.winStats || ({})
    readonly property var winStatsSession: winStatsData.session || ({})
    readonly property var winStatsTotal: winStatsData.total || ({})
    readonly property var livePresenter: viewModel.liveHand || null
    readonly property var liveReading: livePresenter ? livePresenter.snapshot : ({})
    readonly property bool canChoose: !!livePresenter && viewModel.myTurn && viewModel.adviceVisible
                                      && liveReading.candidate_count === viewModel.adviceCandidates.length
    readonly property bool showLiveHand: canChoose && (liveReading.status === "ready" || liveReading.status === "pass")
    readonly property bool handOnScreen: handPanel.visible && !!Window.window && Window.window.visible
                                         && Window.window.visibility !== Window.Minimized
    readonly property int activeCandidateIndex: canChoose
        ? Number(liveReading.candidate_index || 0)
        : (selectedVectorCandidate < (viewModel.adviceCandidates || []).length ? selectedVectorCandidate : 0)
    readonly property var activeHighlightCodes: {
        if (!viewModel.adviceVisible || !viewModel.adviceCandidates || viewModel.adviceCandidates.length === 0)
            return []
        const cand = viewModel.adviceCandidates[activeCandidateIndex] || viewModel.adviceCandidates[0]
        return (cand && !cand.pass && cand.cardCodes) ? cand.cardCodes : []
    }
    readonly property var historyItems: (viewModel && viewModel.handHistoryItems) ? viewModel.handHistoryItems : []
    readonly property string leadSummary: (viewModel && viewModel.leadActionSummary) ? viewModel.leadActionSummary : ""
    readonly property bool settled: viewModel.phase === "ended" || viewModel.phase === "settled"
    readonly property int panelColumns: {
        const unit = bodyFont.height
        if (hasHand && height < unit * 32 && width >= unit * 52)
            return 3
        return width >= Math.max(680, unit * 48) ? 2 : 1
    }

    Connections {
        target: viewModel
        function onAdviceChanged() { page.selectedVectorCandidate = 0 }
    }

    function isCardHighlighted(card) {
        if (!card || activeHighlightCodes.length === 0)
            return false
        const code = Number(card.code !== undefined ? card.code : -1)
        return code >= 0 && activeHighlightCodes.indexOf(code) >= 0
    }

    function reportDisplay() {
        if (!livePresenter || !handOnScreen)
            return
        const strip = liveStrip.visible ? liveStrip : hand
        const bounds = strip.mapToItem(gameViewport, 0, 0, strip.width, strip.height)
        if (bounds.y < -1 || bounds.y + bounds.height > gameViewport.height + 1)
            return
        const marks = liveStrip.visible ? liveStrip.visibleMarkers() : {targets: [], selected: []}
        if (!marks || (!liveStrip.visible && !hand.visible))
            return
        livePresenter.acknowledge_display({
            epoch: liveReading.epoch, frame_seq: liveReading.frame_seq,
            candidate_index: liveReading.candidate_index,
            status: liveStrip.visible ? liveReading.status : "waiting",
            target_slots: marks.targets, selected_slots: marks.selected,
            display_width: Window.window.width, display_height: Window.window.height
        })
    }
    function scheduleDisplay() { Qt.callLater(page.reportDisplay) }
    onLiveReadingChanged: scheduleDisplay()
    onHandOnScreenChanged: scheduleDisplay()
    onWidthChanged: scheduleDisplay()
    onHeightChanged: scheduleDisplay()

    function triggerAutoplayToggle() {
        if (!page.autoplaySession)
            return
        if (page.autoplayEnabled || controlBar.autoplayPendingArm) {
            page.autoplaySession.toggle()
            return
        }
        if (!viewModel.running) {
            if (typeof page.autoplaySession.arm_after_capture === "function") {
                if (page.autoplaySession.arm_after_capture())
                    page.startClicked()
            } else {
                page.startClicked()
            }
            return
        }
        page.autoplaySession.toggle()
    }

    function rematchSummary() {
        const s = rematchInfo
        const parts = []
        if (s.reserved > 0)
            parts.push("待确认 " + s.reserved + " 局")
        if (canStopRematch || s.reserved > 0 || s.confirmed > 0) {
            const limit = s.mode === "count" && s.limit > 0 ? "/" + s.limit : ""
            parts.push("已续 " + (s.confirmed || 0) + limit + " 局")
            if (s.room)
                parts.push(s.room)
        }
        if (s.message)
            parts.push(s.message)
        return parts.join(" · ") || "连续对局未开启"
    }

    FontMetrics {
        id: bodyFont
        font.family: Theme.family
        font.pixelSize: 12
    }

    component PillSwitch: Item {
        id: sw
        property bool checked: false
        property bool pendingStop: false
        property bool hovered: false
        property bool interactiveEnabled: true
        implicitWidth: 30
        implicitHeight: 16

        Rectangle {
            anchors.fill: parent
            radius: 8
            color: !sw.interactiveEnabled ? Theme.inset
                 : sw.pendingStop ? Theme.amber
                 : sw.checked ? Theme.accent
                 : (sw.hovered ? Theme.surfaceHover : Theme.inset)
            border.width: (sw.checked || sw.pendingStop) ? 0 : 1
            border.color: sw.hovered ? Theme.muted : Theme.line
            Behavior on color { ColorAnimation { duration: 140 } }

            Rectangle {
                width: 12
                height: 12
                radius: 6
                y: 2
                x: (sw.checked || sw.pendingStop) ? (parent.width - width - 2) : 2
                color: "#FFFFFF"
                opacity: sw.interactiveEnabled ? 1.0 : 0.55
                Behavior on x { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
            }
        }
    }

    ColumnLayout {
        id: header
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        spacing: page.tight ? 2 : 4

        // Modern Tactical Control Dock (Row 1: Dual Pill Switches + Strategy Chip + PiP Icon; Row 2: High-Signal Status Strip)
        Rectangle {
            id: controlBar
            Layout.fillWidth: true
            readonly property int commandFontSize: page.tight ? 11 : 13
            readonly property bool captureStopping: !!(viewModel && viewModel.stopAfterGame)
            readonly property bool autoplayPaused: !page.autoplayEnabled && page.autoplayInfo.phase === "paused"
            readonly property bool autoplayStopping: page.autoplayEnabled && page.autoplayInfo.stop_after_game === true
            readonly property bool autoplayPendingArm: !page.autoplayEnabled && page.autoplayInfo.pending_arm === true
            readonly property bool anyPendingStop: captureStopping || autoplayStopping
            implicitHeight: dockCol.implicitHeight + (page.tight ? 2 : 10)
            radius: Theme.radiusMd
            color: controlBar.anyPendingStop || controlBar.autoplayPaused ? Theme.amberSoft
                 : page.autoplayEnabled ? Theme.accentSoft
                 : Theme.panel
            border.width: 1
            border.color: controlBar.anyPendingStop || controlBar.autoplayPaused
                ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.72)
                : page.autoplayEnabled
                    ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.45)
                    : Theme.lineSubtle
            Behavior on color { ColorAnimation { duration: 150 } }
            Behavior on border.color { ColorAnimation { duration: 150 } }

            ColumnLayout {
                id: dockCol
                anchors.fill: parent
                anchors.leftMargin: page.tight ? 7 : 10
                anchors.rightMargin: page.tight ? 6 : 9
                anchors.topMargin: page.tight ? 1 : 5
                anchors.bottomMargin: page.tight ? 1 : 5
                spacing: page.tight ? 0 : 4

                // Row 1: Primary Switches (Capture + AutoPlay + Strategy Chip) & PiP Icon
                RowLayout {
                    id: controlRow
                    Layout.fillWidth: true
                    spacing: page.tight ? 5 : 8

                    // Capture Toggle Switch Capsule (objectName: startButton preserved)
                    Button {
                        id: startButton
                        objectName: "startButton"
                        implicitHeight: page.tight ? 20 : 28
                        implicitWidth: startContentRow.implicitWidth + (page.tight ? 8 : 13)
                        text: viewModel.demoMode ? "退出演示"
                            : viewModel.busy ? "请稍候…"
                            : controlBar.captureStopping ? "局末停采集"
                            : viewModel.running ? "停止"
                            : "开始使用"
                        enabled: !viewModel.busy
                        focusPolicy: Qt.StrongFocus
                        Accessible.role: Accessible.Button
                        Accessible.name: text
                        hoverEnabled: true
                        opacity: enabled ? 1.0 : 0.55

                        contentItem: RowLayout {
                            id: startContentRow
                            spacing: 6

                            Rectangle {
                                width: 6; height: 6; radius: 3
                                color: viewModel.demoMode || controlBar.captureStopping ? Theme.amber
                                     : viewModel.running ? Theme.accent
                                     : Theme.faint
                                Behavior on color { ColorAnimation { duration: 140 } }
                            }

                            Text {
                                text: viewModel.demoMode ? "退出演示"
                                    : viewModel.busy ? "请稍候…"
                                    : "采集"
                                color: viewModel.demoMode ? Theme.amber
                                     : controlBar.captureStopping ? Theme.amber
                                     : viewModel.running ? Theme.ink
                                     : Theme.muted
                                font.family: Theme.family
                                font.pixelSize: controlBar.commandFontSize
                                font.weight: Font.DemiBold
                                verticalAlignment: Text.AlignVCenter
                            }

                            Rectangle {
                                visible: controlBar.captureStopping && !viewModel.demoMode
                                radius: Theme.radiusPill
                                color: Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, Theme.dark ? 0.22 : 0.16)
                                implicitHeight: 16
                                implicitWidth: capStopTag.implicitWidth + 8
                                Text {
                                    id: capStopTag
                                    anchors.centerIn: parent
                                    text: "局末停"
                                    color: Theme.amber
                                    font.family: Theme.family
                                    font.pixelSize: 10
                                    font.weight: Font.DemiBold
                                }
                            }

                            PillSwitch {
                                visible: !viewModel.demoMode
                                checked: viewModel.running
                                pendingStop: controlBar.captureStopping
                                hovered: startButton.hovered
                                interactiveEnabled: startButton.enabled
                            }
                        }

                        background: Rectangle {
                            radius: Theme.radiusSm + 2
                            color: startButton.down ? Theme.inset
                                 : startButton.hovered ? Theme.surfaceHover
                                 : (viewModel.demoMode ? Theme.amberSoft : Theme.panelElevated)
                            border.width: startButton.visualFocus ? 2 : 1
                            border.color: startButton.visualFocus ? Theme.accent
                                        : controlBar.captureStopping || viewModel.demoMode
                                            ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.55)
                                        : viewModel.running
                                            ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.35)
                                        : Theme.lineSubtle
                            Behavior on color { ColorAnimation { duration: 130 } }
                        }

                        ToolTip.visible: hovered
                        ToolTip.text: viewModel.demoMode ? "退出离线演示模式"
                                    : controlBar.captureStopping ? "已预约本局结束后停止采集并恢复代理 · 再次点击立即强制停止"
                                    : viewModel.running ? "点击关闭采集（对局进行中时将等本局结束后自动停止，再点立即强停）"
                                    : "开启对局采集并自动接入本机代理"
                        onClicked: {
                            if (viewModel.running || viewModel.demoMode)
                                viewModel.request_stop()
                            else
                                page.startClicked()
                        }
                    }

                    // Hairline divider between Capture and AutoPlay controls
                    Rectangle {
                        visible: autoplayBar.visible
                        implicitWidth: 1
                        implicitHeight: 16
                        color: Theme.line
                        opacity: 0.7
                    }

                    // AutoPlay Switch + Read-Only Unified Strategy Capsule (objectNames preserved)
                    Item {
                        id: autoplayBar
                        objectName: "autoplayBar"
                        visible: !!page.autoplaySession && !viewModel.demoMode
                        Layout.fillWidth: true
                        Layout.minimumWidth: autoplayToggleButton.implicitWidth
                        implicitWidth: autoplayControl.implicitWidth
                        implicitHeight: autoplayControl.implicitHeight
                        readonly property bool autoplayPaused: !page.autoplayEnabled && page.autoplayInfo.phase === "paused"
                        readonly property bool autoplayCompleted: !page.autoplayEnabled && page.autoplayInfo.phase === "completed"
                        readonly property bool autoplayStopping: page.autoplayEnabled && page.autoplayInfo.stop_after_game === true
                        readonly property bool autoplayPendingArm: !page.autoplayEnabled && page.autoplayInfo.pending_arm === true
                        readonly property string unifiedPresetLabel: "持续连打 · 强牌2× · 自动队长"
                        readonly property string unifiedPresetTooltip: "开启自动出牌即统一执行：持续连打、强牌 2× 加倍（单机 ≥7.30 / 双排合力 ≥12.20 + 对手超加刹车）与双排自动识别队长；对局中点击自动开关可预约局末停，按 F9 随时急停"
                        readonly property string modeShortLabel: "持续连打"

                        RowLayout {
                            id: autoplayControl
                            objectName: "autoplayControl"
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: page.tight ? 4 : 6

                            // AutoPlay Pill Toggle Switch Button (objectName: autoplayToggleButton preserved)
                            Button {
                                id: autoplayToggleButton
                                objectName: "autoplayToggleButton"
                                implicitHeight: page.tight ? 20 : 28
                                implicitWidth: apToggleRow.implicitWidth + (page.tight ? 8 : 13)
                                text: page.autoplayEnabled
                                    ? (autoplayBar.autoplayStopping
                                        ? ("局末停 · " + autoplayBar.modeShortLabel)
                                        : ("停止自动 (F9) · " + autoplayBar.modeShortLabel))
                                    : (autoplayBar.autoplayPendingArm
                                        ? "启动采集中…（取消自动）"
                                        : (autoplayBar.autoplayPaused
                                            ? ("重新开启 · " + autoplayBar.modeShortLabel)
                                            : ("自动 · " + autoplayBar.modeShortLabel)))
                                enabled: page.autoplayEnabled || autoplayBar.autoplayPendingArm || (
                                    !viewModel.busy && !viewModel.demoMode
                                )
                                focusPolicy: Qt.StrongFocus
                                Accessible.role: Accessible.Button
                                Accessible.name: text
                                opacity: enabled ? 1.0 : 0.45
                                hoverEnabled: true

                                contentItem: RowLayout {
                                    id: apToggleRow
                                    spacing: 6

                                    Text {
                                        text: autoplayBar.autoplayPendingArm ? "启动中…"
                                            : autoplayBar.autoplayPaused ? "恢复自动"
                                            : "自动"
                                        color: autoplayBar.autoplayStopping || autoplayBar.autoplayPaused || autoplayBar.autoplayPendingArm ? Theme.amber
                                             : page.autoplayEnabled ? Theme.accent
                                             : Theme.ink
                                        font.family: Theme.family
                                        font.pixelSize: controlBar.commandFontSize
                                        font.weight: Font.DemiBold
                                        verticalAlignment: Text.AlignVCenter
                                    }

                                    Rectangle {
                                        visible: autoplayBar.autoplayStopping
                                        radius: Theme.radiusPill
                                        color: Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, Theme.dark ? 0.22 : 0.16)
                                        implicitHeight: 16
                                        implicitWidth: apStopTag.implicitWidth + 8
                                        Text {
                                            id: apStopTag
                                            anchors.centerIn: parent
                                            text: "局末停"
                                            color: Theme.amber
                                            font.family: Theme.family
                                            font.pixelSize: 10
                                            font.weight: Font.DemiBold
                                        }
                                    }

                                    PillSwitch {
                                        checked: page.autoplayEnabled
                                        pendingStop: autoplayBar.autoplayStopping || autoplayBar.autoplayPendingArm
                                        hovered: autoplayToggleButton.hovered
                                        interactiveEnabled: autoplayToggleButton.enabled
                                    }
                                }

                                background: Rectangle {
                                    radius: Theme.radiusSm + 2
                                    color: autoplayToggleButton.down ? Theme.inset
                                         : autoplayToggleButton.hovered ? Theme.surfaceHover
                                         : Theme.panelElevated
                                    border.width: autoplayToggleButton.visualFocus ? 2 : 1
                                    border.color: autoplayToggleButton.visualFocus ? Theme.accent
                                                : (autoplayBar.autoplayStopping || autoplayBar.autoplayPaused || autoplayBar.autoplayPendingArm)
                                                    ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.60)
                                                : page.autoplayEnabled
                                                    ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.45)
                                                : Theme.lineSubtle
                                    Behavior on color { ColorAnimation { duration: 130 } }
                                }

                                ToolTip.visible: hovered
                                ToolTip.text: autoplayBar.autoplayStopping
                                    ? "已预约本局结束后停止自动出牌（不换桌）· 再次点击或按 F9 立即急停"
                                    : autoplayBar.autoplayPendingArm
                                        ? "正在启动采集，就绪后自动开启自动出牌 · 再次点击或按 F9 取消自动开启"
                                    : page.autoplayEnabled
                                        ? "点击关闭自动出牌（对局进行中时等本局结束后停，再点或按 F9 立即急停）"
                                        : ((!viewModel.running ? "一键开启采集并启用自动出牌（" : "开启自动出牌（")
                                           + autoplayBar.unifiedPresetLabel
                                           + "，按 F9 随时急停）")
                                onClicked: page.triggerAutoplayToggle()
                            }

                            // Read-Only Unified Strategy Capsule (objectName preserved; non-clickable)
                            Button {
                                id: autoplayModeMenuButton
                                objectName: "autoplayModeMenuButton"
                                leftPadding: page.tight ? 6 : 9
                                rightPadding: page.tight ? 6 : 9
                                topPadding: 0
                                bottomPadding: 0
                                implicitHeight: page.tight ? 20 : 25
                                implicitWidth: Math.ceil(modeChipLabel.implicitWidth) + leftPadding + rightPadding
                                Layout.maximumWidth: Math.max(0, autoplayBar.width - autoplayToggleButton.width - autoplayControl.spacing)
                                text: autoplayBar.unifiedPresetLabel
                                enabled: false
                                focusPolicy: Qt.NoFocus
                                Accessible.role: Accessible.StaticText
                                Accessible.name: "自动出牌统一策略：" + text
                                opacity: 0.94

                                HoverHandler {
                                    id: modePillHover
                                }

                                contentItem: Text {
                                    id: modeChipLabel
                                    text: autoplayBar.unifiedPresetLabel
                                    color: page.autoplayEnabled ? Theme.accent : Theme.muted
                                    font.family: Theme.family
                                    font.pixelSize: page.tight ? 10 : 12
                                    font.weight: Font.Medium
                                    verticalAlignment: Text.AlignVCenter
                                    horizontalAlignment: Text.AlignHCenter
                                    elide: Text.ElideRight
                                    textFormat: Text.PlainText
                                }

                                background: Rectangle {
                                    radius: Theme.radiusPill
                                    color: page.autoplayEnabled ? Theme.accentSoft : Theme.inset
                                    border.width: 1
                                    border.color: page.autoplayEnabled
                                        ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.35)
                                        : Theme.lineSubtle
                                }

                                ToolTip.visible: modePillHover.hovered
                                ToolTip.text: autoplayBar.unifiedPresetTooltip
                            }

                            Item { Layout.fillWidth: true }
                        }
                    }

                    Item {
                        visible: !autoplayBar.visible
                        Layout.fillWidth: true
                    }

                    // Icon-only PiP Ghost Button (objectName: floatingButton + onClicked: page.floatingRequested() preserved)
                    Button {
                        id: floatingButton
                        objectName: "floatingButton"
                        implicitWidth: page.tight ? 20 : 26
                        implicitHeight: page.tight ? 20 : 26
                        focusPolicy: Qt.StrongFocus
                        Accessible.role: Accessible.Button
                        Accessible.name: "切换为置顶迷你小窗"
                        hoverEnabled: true

                        contentItem: Item {
                            implicitWidth: 16
                            implicitHeight: 14
                            // Vector Picture-in-Picture icon (pure QtQuick primitives, crisp on any DPI)
                            Rectangle {
                                anchors.centerIn: parent
                                width: 15
                                height: 12
                                radius: 2.5
                                color: "transparent"
                                border.width: 1.5
                                border.color: floatingButton.hovered ? Theme.ink : Theme.muted
                                Rectangle {
                                    width: 6
                                    height: 4.5
                                    radius: 1.2
                                    anchors.right: parent.right
                                    anchors.bottom: parent.bottom
                                    anchors.rightMargin: 2
                                    anchors.bottomMargin: 2
                                    color: floatingButton.hovered ? Theme.accent : Theme.muted
                                }
                            }
                        }

                        background: Rectangle {
                            radius: Theme.radiusSm + 2
                            color: floatingButton.down ? Theme.inset
                                 : floatingButton.hovered ? Theme.surfaceHover
                                 : "transparent"
                            border.width: floatingButton.visualFocus ? 2 : (floatingButton.hovered ? 1 : 0)
                            border.color: floatingButton.visualFocus ? Theme.accent : Theme.line
                            Behavior on color { ColorAnimation { duration: 120 } }
                        }

                        ToolTip.visible: hovered
                        ToolTip.text: "切换为置顶迷你小窗"
                        onClicked: page.floatingRequested()
                    }
                }

                // Subtle separator inside unified dock
                Rectangle {
                    visible: !page.tight
                    Layout.fillWidth: true
                    implicitHeight: 1
                    color: controlBar.anyPendingStop || controlBar.autoplayPaused
                        ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.25)
                        : Theme.lineSubtle
                    opacity: 0.75
                }

                // Row 2: High-Signal Tactical Status Strip (replaces low-value play/pass counters!)
                RowLayout {
                    id: statusStripRow
                    Layout.fillWidth: true
                    spacing: 6

                    Text {
                        id: statusTitleText
                        objectName: "assistantStatusTitle"
                        text: viewModel.demoMode ? "离线演示" : viewModel.statusTitle
                        color: viewModel.demoMode ? Theme.amber
                             : controlBar.anyPendingStop ? Theme.amber
                             : (viewModel.myTurn ? Theme.accent : Theme.ink)
                        font.family: Theme.family
                        font.pixelSize: page.tight ? 9 : 12
                        font.weight: Font.DemiBold
                        verticalAlignment: Text.AlignVCenter
                    }

                    Text {
                        visible: autoplayStatus.text !== ""
                        text: "·"
                        color: Theme.faint
                        font.family: Theme.family
                        font.pixelSize: page.tight ? 10 : 12
                    }

                    Text {
                        id: autoplayStatus
                        objectName: "autoplayStatusText"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        text: {
                            if (viewModel.demoMode)
                                return viewModel.statusDetail || "离线静态演示局面"
                            if (controlBar.captureStopping)
                                return "本局结束后自动停止采集并恢复代理"
                            if (!page.autoplaySession)
                                return viewModel.statusDetail || ""
                            const s = page.autoplayInfo || ({})
                            const rawMsg = String(s.message || "自动待机")
                            if (autoplayBar.autoplayPaused)
                                return "已暂停 · " + rawMsg
                            if (autoplayBar.autoplayCompleted)
                                return rawMsg
                            if (autoplayBar.autoplayStopping)
                                return "本局结束后自动停止（不换桌）"

                            const cleanMsg = rawMsg
                                .replace(/（F9\s*急停）/g, "")
                                .replace(/（按\s*F9\s*随时急停）/g, "")
                                .replace(/\(F9急停\)/g, "")
                                .trim()

                            const parts = []
                            // 1. Run progress (games completed / target limit)
                            const doneGames = Number(s.games_completed || 0)
                            if (page.autoplayEnabled && autoplayBar.continueMode === "count" && autoplayBar.gameLimit > 0) {
                                parts.push("进度 " + doneGames + "/" + autoplayBar.gameLimit + " 局")
                            } else if (doneGames > 0) {
                                parts.push("已完 " + doneGames + " 局")
                            }

                            // 2. Current-game opening strength & 2x doubling outcome (high-signal!)
                            const curScore = s.current_opening_strength
                            const curDec = String(s.current_double_decision || "")
                            const hasScore = curScore !== undefined && curScore !== null && curScore !== ""
                            if (curDec === "double_2x") {
                                parts.push(hasScore ? ("本局 2× (" + Number(curScore).toFixed(2) + "分)") : "本局 2×")
                            } else if (hasScore) {
                                parts.push("起手 " + Number(curScore).toFixed(2) + "分")
                            } else if (Number(s.doubles || 0) > 0) {
                                parts.push("本轮 2× " + Number(s.doubles) + "局")
                            }

                            // 3. Current tactical action / state
                            if (cleanMsg)
                                parts.push(cleanMsg)
                            return parts.join(" · ")
                        }
                        color: controlBar.anyPendingStop || autoplayBar.autoplayPaused ? Theme.amber
                             : page.autoplayEnabled ? Theme.accent
                             : Theme.muted
                        font.family: Theme.family
                        font.pixelSize: page.tight ? 10 : 12
                        font.weight: (controlBar.anyPendingStop || autoplayBar.autoplayPaused) ? Font.DemiBold : Font.Normal
                        textFormat: Text.PlainText
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                        HoverHandler { id: autoplayStatusHover }
                        ToolTip.visible: autoplayStatusHover.hovered && autoplayStatus.text !== ""
                        ToolTip.text: autoplayStatus.text
                    }

                    // Immediate force-stop action chip (appears only when pending stop-after-game)
                    Button {
                        id: stopNowButton
                        objectName: "stopNowButton"
                        visible: controlBar.anyPendingStop && !viewModel.demoMode
                        implicitHeight: 19
                        implicitWidth: stopNowLbl.implicitWidth + 12
                        focusPolicy: Qt.StrongFocus
                        hoverEnabled: true
                        Accessible.role: Accessible.Button
                        Accessible.name: "立即停止"
                        contentItem: Text {
                            id: stopNowLbl
                            text: "立即停止"
                            color: Theme.danger
                            font.family: Theme.family
                            font.pixelSize: 10
                            font.weight: Font.DemiBold
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        background: Rectangle {
                            radius: Theme.radiusPill
                            color: stopNowButton.down || stopNowButton.hovered
                                ? Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, Theme.dark ? 0.25 : 0.16)
                                : Theme.dangerSoft
                            border.width: 1
                            border.color: Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.45)
                        }
                        onClicked: {
                            if (controlBar.captureStopping) {
                                if (viewModel && typeof viewModel.request_stop_immediately === "function")
                                    viewModel.request_stop_immediately()
                                else
                                    viewModel.request_stop()
                            } else if (page.autoplaySession) {
                                if (typeof page.autoplaySession.stop_immediately === "function")
                                    page.autoplaySession.stop_immediately()
                                else
                                    page.autoplaySession.set_enabled(false)
                            }
                        }
                    }

                    // Subtle F9 hotkey keycap badge (shown when AutoPlay active & not pending stop)
                    Rectangle {
                        visible: page.autoplayEnabled && !controlBar.anyPendingStop && !viewModel.demoMode
                        radius: 4
                        color: Theme.inset
                        border.width: 1
                        border.color: Theme.lineSubtle
                        implicitHeight: 17
                        implicitWidth: f9HintLbl.implicitWidth + 10
                        Text {
                            id: f9HintLbl
                            anchors.centerIn: parent
                            text: "F9 急停"
                            color: Theme.faint
                            font.family: Theme.monoFamily
                            font.pixelSize: 9
                            font.weight: Font.Medium
                        }
                    }

                    // Compact live PeerSync status badge (always visible even in compact/tight mode)
                    Rectangle {
                        id: assistantPeerSyncBadge
                        objectName: "assistantPeerSyncBadge"
                        visible: page.showPeerSyncChip
                        readonly property string syncState: String((page.peerSyncData && page.peerSyncData.state) ? page.peerSyncData.state : "disabled")
                        readonly property string syncTone: String((page.peerSyncData && page.peerSyncData.tone) ? page.peerSyncData.tone : "neutral")
                        readonly property string syncErr: String((page.peerSyncData && page.peerSyncData.last_error) ? page.peerSyncData.last_error : "")
                        readonly property bool isSoloOff: !!(page.peerSyncData && page.peerSyncData.configured) && page.peerSyncRoomChoice === "off"
                        readonly property bool isConflict: syncState === "conflict"
                        readonly property string chipLabel: {
                            if (!page.peerSyncData || !page.peerSyncData.configured) {
                                return syncErr.indexOf("preset_invalid") === 0 ? "双机预设异常" : "双机未配置"
                            }
                            if (isSoloOff) return "单机模式"
                            if (syncErr.indexOf("session_taken_over") === 0) return "同ID互踢"
                            if (syncErr.indexOf("clock_skew") === 0) return page.peerSyncRoomLabel + "·时钟偏差"
                            if (isConflict) {
                                const totalOnline = Number(page.peerSyncData.online_peer_count || 2) + 1
                                return page.tight
                                    ? (page.peerSyncRoomLabel + "超员·分房")
                                    : (page.peerSyncRoomLabel + "超员(" + totalOnline + "台)·分房")
                            }
                            if (syncState === "connected") {
                                const rtt = page.peerSyncData.last_rtt_ms
                                return (rtt !== null && rtt !== undefined && Number(rtt) >= 0)
                                    ? (page.peerSyncRoomLabel + "·" + Math.round(Number(rtt)) + "ms")
                                    : (page.peerSyncRoomLabel + "·双机已连")
                            }
                            if (syncState === "waiting_peer") return page.peerSyncRoomLabel + "·等队友"
                            if (syncState === "connecting") return page.peerSyncRoomLabel + "·连接中"
                            return page.peerSyncRoomLabel + "·离线"
                        }
                        readonly property color dotColor: {
                            if (isSoloOff) return Theme.faint
                            if (syncErr !== "" || syncTone === "danger") return Theme.danger
                            if (isConflict || syncTone === "warning" || (!page.peerSyncData.configured && page.isDualModelActive)) return Theme.amber
                            if (syncState === "connected" || syncTone === "success") return Theme.accent
                            if (syncState === "waiting_peer" || syncState === "connecting" || syncTone === "info") return Theme.info
                            return Theme.faint
                        }
                        radius: Theme.radiusPill
                        color: isConflict
                            ? (peerSyncBadgeMouse.containsMouse
                                ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, Theme.dark ? 0.28 : 0.22)
                                : Theme.amberSoft)
                            : (peerSyncBadgeMouse.containsMouse ? Theme.surfaceHover : Theme.inset)
                        border.width: 1
                        border.color: (isConflict || syncErr !== "" || (!page.peerSyncData.configured && page.isDualModelActive))
                            ? Qt.rgba(dotColor.r, dotColor.g, dotColor.b, 0.58)
                            : Theme.lineSubtle
                        implicitHeight: page.tight ? 15 : 18
                        implicitWidth: peerSyncBadgeRow.implicitWidth + (page.tight ? 8 : 10)

                        RowLayout {
                            id: peerSyncBadgeRow
                            anchors.centerIn: parent
                            spacing: page.tight ? 3 : 4
                            Rectangle {
                                width: page.tight ? 5 : 6
                                height: page.tight ? 5 : 6
                                radius: width / 2
                                color: assistantPeerSyncBadge.dotColor
                            }
                            Text {
                                objectName: "assistantPeerSyncText"
                                text: assistantPeerSyncBadge.chipLabel
                                color: (assistantPeerSyncBadge.syncState === "connected") ? Theme.ink : assistantPeerSyncBadge.dotColor
                                font.family: Theme.family
                                font.pixelSize: page.tight ? 9 : 10
                                font.weight: assistantPeerSyncBadge.isConflict ? Font.DemiBold : Font.Medium
                                textFormat: Text.PlainText
                            }
                        }

                        MouseArea {
                            id: peerSyncBadgeMouse
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (page.peerSyncData && page.peerSyncData.configured)
                                    peerSyncRoomMenu.open()
                                else if (viewModel && typeof viewModel.navigate === "function")
                                    viewModel.navigate("settings")
                            }
                        }

                        Menu {
                            id: peerSyncRoomMenu
                            objectName: "peerSyncRoomMenu"
                            y: assistantPeerSyncBadge.height + 3

                            MenuItem {
                                enabled: false
                                text: "当前：" + page.peerSyncRoomLabel + " · "
                                    + String((page.peerSyncData && page.peerSyncData.status_text) ? page.peerSyncData.status_text : "")
                            }
                            MenuSeparator {}
                            MenuItem {
                                objectName: "peerSyncRoomMenuItem_1"
                                text: "1 号房（默认 · 2台免配）"
                                checkable: true
                                checked: page.peerSyncRoomChoice === "1"
                                onTriggered: {
                                    page.selectPeerSyncRoom("1")
                                    checked = Qt.binding(function() { return page.peerSyncRoomChoice === "1" })
                                }
                            }
                            MenuItem {
                                objectName: "peerSyncRoomMenuItem_2"
                                text: "2 号房"
                                checkable: true
                                checked: page.peerSyncRoomChoice === "2"
                                onTriggered: {
                                    page.selectPeerSyncRoom("2")
                                    checked = Qt.binding(function() { return page.peerSyncRoomChoice === "2" })
                                }
                            }
                            MenuItem {
                                objectName: "peerSyncRoomMenuItem_3"
                                text: "3 号房"
                                checkable: true
                                checked: page.peerSyncRoomChoice === "3"
                                onTriggered: {
                                    page.selectPeerSyncRoom("3")
                                    checked = Qt.binding(function() { return page.peerSyncRoomChoice === "3" })
                                }
                            }
                            MenuItem {
                                objectName: "peerSyncRoomMenuItem_4"
                                text: "4 号房"
                                checkable: true
                                checked: page.peerSyncRoomChoice === "4"
                                onTriggered: {
                                    page.selectPeerSyncRoom("4")
                                    checked = Qt.binding(function() { return page.peerSyncRoomChoice === "4" })
                                }
                            }
                            MenuSeparator {}
                            MenuItem {
                                objectName: "peerSyncRoomMenuItem_off"
                                text: "单机模式（暂停双机联机）"
                                checkable: true
                                checked: page.peerSyncRoomChoice === "off"
                                onTriggered: {
                                    page.selectPeerSyncRoom("off")
                                    checked = Qt.binding(function() { return page.peerSyncRoomChoice === "off" })
                                }
                            }
                            MenuItem {
                                objectName: "peerSyncRoomMenuItem_settings"
                                text: "自定义房号 / 更多设置…"
                                onTriggered: if (viewModel && typeof viewModel.navigate === "function") viewModel.navigate("settings")
                            }
                        }

                        ToolTip.visible: peerSyncBadgeMouse.containsMouse && !peerSyncRoomMenu.visible
                        ToolTip.text: String((page.peerSyncData && page.peerSyncData.status_text) ? page.peerSyncData.status_text : "双机通道状态")
                            + (page.peerSyncData && page.peerSyncData.configured ? "（点击切换组队房号）" : "（点击查看设置）")
                    }

                    // Compact live Blade / CPU health badge (shows hardware mode, base latency, fuse count)
                    Rectangle {
                        id: assistantBladeHealthBadge
                        objectName: "assistantBladeHealthBadge"
                        visible: page.showBladeHealthChip
                        readonly property color dotColor: page.bladeHealthSeverity === "critical"
                            ? Theme.danger
                            : (page.bladeHealthSeverity === "warning" ? Theme.amber : Theme.accent)
                        radius: Theme.radiusPill
                        color: page.bladeHealthSeverity === "critical"
                            ? Theme.dangerSoft
                            : (page.bladeHealthSeverity === "warning" ? Theme.amberSoft : Theme.inset)
                        border.width: 1
                        border.color: page.bladeHealthSeverity === "ok"
                            ? Theme.lineSubtle
                            : Qt.rgba(dotColor.r, dotColor.g, dotColor.b, 0.58)
                        implicitHeight: page.tight ? 15 : 18
                        implicitWidth: bladeHealthBadgeRow.implicitWidth + (page.tight ? 8 : 10)

                        RowLayout {
                            id: bladeHealthBadgeRow
                            anchors.centerIn: parent
                            spacing: page.tight ? 3 : 4
                            Rectangle {
                                width: page.tight ? 5 : 6
                                height: page.tight ? 5 : 6
                                radius: width / 2
                                color: assistantBladeHealthBadge.dotColor
                            }
                            Text {
                                objectName: "assistantBladeHealthLabel"
                                text: String((page.bladeHealthData && page.bladeHealthData.badge_text) ? page.bladeHealthData.badge_text : "Blade 正常")
                                color: page.bladeHealthSeverity === "critical"
                                    ? Theme.danger
                                    : (page.bladeHealthSeverity === "warning" ? Theme.amber : Theme.muted)
                                font.family: Theme.monoFamily
                                font.pixelSize: page.tight ? 9 : 10
                                font.weight: page.bladeHealthSeverity === "ok" ? Font.Medium : Font.DemiBold
                                textFormat: Text.PlainText
                            }
                        }

                        MouseArea {
                            id: bladeHealthBadgeMouse
                            anchors.fill: parent
                            hoverEnabled: true
                        }
                        ToolTip.visible: bladeHealthBadgeMouse.containsMouse
                        ToolTip.text: String((page.bladeHealthData && page.bladeHealthData.tooltip) ? page.bladeHealthData.tooltip : "Blade 实时算力健康监控")
                    }
                }
            }
        }

        // In-window multi-PC room conflict guidance banner (never steals game focus; auto-hides once <= 2 online)
        Rectangle {
            id: peerSyncConflictBanner
            objectName: "peerSyncConflictBanner"
            visible: page.showPeerSyncConflictBanner
            Layout.fillWidth: true
            radius: Theme.radiusMd
            color: Theme.amberSoft
            border.width: 1
            border.color: Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.55)
            implicitHeight: conflictBannerCol.implicitHeight + (page.tight ? 10 : 14)

            ColumnLayout {
                id: conflictBannerCol
                anchors.fill: parent
                anchors.margins: page.tight ? 5 : 7
                spacing: page.tight ? 4 : 6

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    Rectangle {
                        width: 7; height: 7; radius: 3.5
                        color: Theme.amber
                        Layout.alignment: Qt.AlignVCenter
                    }
                    Text {
                        objectName: "peerSyncConflictText"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        readonly property int totalOnline: Number((page.peerSyncData && page.peerSyncData.online_peer_count) ? page.peerSyncData.online_peer_count : 2) + 1
                        readonly property string peerNames: page.peerSyncConflictPeerNames()
                        text: "当前 " + page.peerSyncRoomLabel + " 同时在线 " + totalOnline + " 台"
                            + (peerNames !== "" ? ("（含 " + peerNames + "）") : "")
                            + "，已暂停传牌以防串包 · 请两两约好同一房号："
                        color: Theme.ink
                        font.family: Theme.family
                        font.pixelSize: page.tight ? 10 : 11
                        font.weight: Font.DemiBold
                        wrapMode: Text.WordWrap
                        textFormat: Text.PlainText
                    }
                }

                Flow {
                    Layout.fillWidth: true
                    spacing: 6

                    Repeater {
                        model: [
                            { code: "1", label: "1房" },
                            { code: "2", label: "2房" },
                            { code: "3", label: "3房" },
                            { code: "4", label: "4房" },
                            { code: "off", label: "单机关闭" }
                        ]
                        delegate: Button {
                            id: conflictRoomBtn
                            required property var modelData
                            objectName: "conflictRoomBtn_" + modelData.code
                            readonly property bool isCurrent: page.peerSyncRoomChoice === modelData.code
                            text: isCurrent ? (modelData.label + " (当前)") : modelData.label
                            enabled: !isCurrent
                            hoverEnabled: true
                            implicitHeight: page.tight ? 22 : 24
                            implicitWidth: conflictRoomLbl.implicitWidth + 14
                            contentItem: Text {
                                id: conflictRoomLbl
                                text: conflictRoomBtn.text
                                color: conflictRoomBtn.isCurrent ? Theme.amber
                                     : (conflictRoomBtn.modelData.code === "off" ? Theme.muted : Theme.ink)
                                font.family: Theme.family
                                font.pixelSize: page.tight ? 10 : 11
                                font.weight: conflictRoomBtn.isCurrent ? Font.DemiBold : Font.Medium
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                                textFormat: Text.PlainText
                            }
                            background: Rectangle {
                                radius: Theme.radiusPill
                                color: conflictRoomBtn.isCurrent ? Theme.inset
                                     : (conflictRoomBtn.down ? Theme.inset
                                        : (conflictRoomBtn.hovered ? Theme.surfaceHover : Theme.panelElevated))
                                border.width: 1
                                border.color: conflictRoomBtn.isCurrent
                                    ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.55)
                                    : (conflictRoomBtn.hovered ? Theme.accent : Theme.line)
                            }
                            onClicked: page.selectPeerSyncRoom(modelData.code)
                        }
                    }

                    Button {
                        id: conflictCustomRoomToggle
                        objectName: "conflictCustomRoomToggle"
                        text: page.conflictCustomRoomOpen ? "收起自定义" : "自定义…"
                        hoverEnabled: true
                        implicitHeight: page.tight ? 22 : 24
                        implicitWidth: conflictCustomLbl.implicitWidth + 14
                        contentItem: Text {
                            id: conflictCustomLbl
                            text: conflictCustomRoomToggle.text
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 10 : 11
                            font.weight: Font.Medium
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                            textFormat: Text.PlainText
                        }
                        background: Rectangle {
                            radius: Theme.radiusPill
                            color: conflictCustomRoomToggle.hovered ? Theme.surfaceHover : "transparent"
                            border.width: 1
                            border.color: Theme.line
                        }
                        onClicked: page.conflictCustomRoomOpen = !page.conflictCustomRoomOpen
                    }
                }

                RowLayout {
                    visible: page.conflictCustomRoomOpen
                    Layout.fillWidth: true
                    spacing: 6

                    TextField {
                        id: conflictCustomRoomField
                        objectName: "conflictCustomRoomField"
                        Layout.fillWidth: true
                        implicitHeight: 26
                        placeholderText: "输入自定义房号（字母/数字，如 team2）"
                        placeholderTextColor: Theme.faint
                        color: Theme.ink
                        font.family: Theme.family
                        font.pixelSize: 11
                        leftPadding: 8
                        rightPadding: 8
                        background: Rectangle {
                            radius: Theme.radiusSm
                            color: Theme.inset
                            border.width: 1
                            border.color: conflictCustomRoomField.activeFocus ? Theme.accent : Theme.line
                        }
                        onAccepted: {
                            const val = text.trim()
                            if (val !== "") page.selectPeerSyncRoom(val)
                        }
                    }

                    ActionButton {
                        objectName: "conflictCustomRoomApplyButton"
                        text: "切房"
                        primary: true
                        implicitHeight: 26
                        horizontalPadding: 10
                        font.pixelSize: 11
                        enabled: conflictCustomRoomField.text.trim() !== ""
                        onClicked: page.selectPeerSyncRoom(conflictCustomRoomField.text.trim())
                    }
                }

                Text {
                    visible: String((page.peerSyncData && page.peerSyncData.room_error) ? page.peerSyncData.room_error : "") !== ""
                    Layout.fillWidth: true
                    text: String((page.peerSyncData && page.peerSyncData.room_error) ? page.peerSyncData.room_error : "")
                    color: Theme.danger
                    font.family: Theme.family
                    font.pixelSize: 10
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                }
            }
        }

        // In-window Blade fuse / CPU bottleneck alert banner (never steals game focus)
        Rectangle {
            id: bladeHealthBanner
            objectName: "bladeHealthBanner"
            visible: page.showBladeHealthBanner
            Layout.fillWidth: true
            radius: Theme.radiusMd
            readonly property bool isCritical: page.bladeHealthSeverity === "critical"
            color: isCritical ? Theme.dangerSoft : Theme.amberSoft
            border.width: 1
            border.color: isCritical
                ? Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.65)
                : Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.55)
            implicitHeight: bladeBannerRow.implicitHeight + (page.tight ? 8 : 12)

            RowLayout {
                id: bladeBannerRow
                anchors.fill: parent
                anchors.margins: page.tight ? 4 : 6
                spacing: 6
                Rectangle {
                    width: 7; height: 7; radius: 3.5
                    color: bladeHealthBanner.isCritical ? Theme.danger : Theme.amber
                    Layout.alignment: Qt.AlignVCenter
                }
                Text {
                    objectName: "bladeHealthBannerText"
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: String((page.bladeHealthData && page.bladeHealthData.banner_text) ? page.bladeHealthData.banner_text : "")
                    color: bladeHealthBanner.isCritical ? Theme.danger : Theme.ink
                    font.family: Theme.family
                    font.pixelSize: page.tight ? 10 : 11
                    font.weight: Font.DemiBold
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                }
                Button {
                    objectName: "bladeHealthDismissBtn"
                    visible: !bladeHealthBanner.isCritical
                    text: "忽略"
                    hoverEnabled: true
                    implicitHeight: page.tight ? 20 : 22
                    implicitWidth: bladeDismissLbl.implicitWidth + 12
                    contentItem: Text {
                        id: bladeDismissLbl
                        text: parent.text
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: 10
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                        textFormat: Text.PlainText
                    }
                    background: Rectangle {
                        radius: Theme.radiusPill
                        color: parent.hovered ? Theme.surfaceHover : Theme.inset
                        border.width: 1
                        border.color: Theme.lineSubtle
                    }
                    onClicked: page.dismissedBladeAlertSeq = page.bladeHealthAlertSeq
                }
            }
        }

        // Compact conditional rematch strip (only appears when standalone rematch session is active/confirmed)
        RowLayout {
            visible: page.showRematchHeader
            Layout.fillWidth: true
            spacing: 6

            Text {
                id: rematchStatus
                objectName: "rematchStatusText"
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: page.rematchSummary()
                color: page.canStopRematch ? Theme.accent : Theme.muted
                font.family: Theme.family
                font.pixelSize: 11
                textFormat: Text.PlainText
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                Accessible.name: text
                HoverHandler { id: statusHover }
                ToolTip.visible: statusHover.hovered && rematchStatus.truncated
                ToolTip.text: text
            }

            ActionButton {
                id: stopButton
                objectName: "rematchStopButton"
                text: "本局后停止"
                font.pixelSize: page.tight ? 11 : 12
                enabled: page.canStopRematch
                implicitHeight: page.tight ? 22 : 25
                horizontalPadding: page.tight ? 6 : 8
                onClicked: page.rematchSession.stop()
            }
        }
    }

    // Non-scrolling tactical viewport: prevents accidental mouse wheel / drag contention with AutoPlay
    Flickable {
        id: gameViewport
        objectName: "assistantGameViewport"
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.topMargin: !viewModel.boardAvailable ? 12 : (page.tight ? 2 : page.spacingUnit)
        contentWidth: width
        contentHeight: content.implicitHeight
        interactive: false
        flickableDirection: Flickable.VerticalFlick
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AlwaysOff }
        onContentYChanged: page.scheduleDisplay()
    }

    ColumnLayout {
        id: content
        objectName: "assistantContent"
        parent: gameViewport.contentItem
        width: gameViewport.width
        spacing: !viewModel.boardAvailable ? 12 : (page.tight ? 2 : page.spacingUnit)

        Rectangle {
            objectName: "statusErrorBanner"
            readonly property bool isAlert: viewModel.statusTone === "danger" || viewModel.statusTone === "warning"
            visible: isAlert && viewModel.lastError !== ""
            Layout.fillWidth: true
            implicitHeight: errorContent.implicitHeight + 10
            radius: Theme.radiusMd
            color: Theme.toneSoft(viewModel.statusTone)
            border.color: Theme.toneColor(viewModel.statusTone)
            RowLayout {
                id: errorContent
                anchors.fill: parent
                anchors.margins: 5
                spacing: 8
                SelectableText {
                    objectName: "statusErrorText"
                    text: viewModel.lastError
                    color: Theme.toneColor(viewModel.statusTone)
                    font.family: Theme.family
                    font.pixelSize: 12
                    Layout.fillWidth: true
                    maxVisibleHeight: 50
                }
                ActionButton { objectName: "viewDiagnosticsButton"; text: "查看诊断"; subtle: true; implicitHeight: 26; onClicked: viewModel.navigate("diagnostics") }
            }
        }

        Rectangle {
            id: waitingGuide
            objectName: "waitingConnectionGuide"
            readonly property bool isIdleAlert: viewModel.statusTone === "danger" || viewModel.statusTone === "warning"
            readonly property bool modelReady: viewModel.modelState === "loaded" || viewModel.modelState === "ready"
            readonly property bool modelFailed: ["error", "timeout", "unavailable"].indexOf(String(viewModel.modelState || "")) >= 0
            visible: !viewModel.boardAvailable && !(isIdleAlert && viewModel.lastError !== "")
            Layout.fillWidth: true
            implicitHeight: waitingContent.implicitHeight + 36
            radius: Theme.radiusLg
            color: Theme.panel
            border.width: 1
            border.color: isIdleAlert
                ? Theme.toneColor(viewModel.statusTone)
                : (page.autoplayEnabled
                   ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.35)
                   : Theme.lineSubtle)

            ColumnLayout {
                id: waitingContent
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 18
                spacing: 14

                // Layer 1: Harmonious 17px status header + concise 13px guidance
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 9

                        Item {
                            Layout.preferredWidth: 20
                            Layout.preferredHeight: 20
                            Layout.alignment: Qt.AlignVCenter

                            Rectangle {
                                id: idleBreathRing
                                anchors.fill: parent
                                radius: 10
                                color: waitingGuide.isIdleAlert
                                    ? Theme.toneColor(viewModel.statusTone)
                                    : (controlBar.autoplayPendingArm || controlBar.autoplayPaused ? Theme.amber : Theme.accent)
                                opacity: 0.18
                                SequentialAnimation on opacity {
                                    running: waitingGuide.visible && !!Window.window && Window.window.visible
                                    loops: Animation.Infinite
                                    NumberAnimation { to: 0.28; duration: 1500; easing.type: Easing.InOutSine }
                                    NumberAnimation { to: 0.12; duration: 1500; easing.type: Easing.InOutSine }
                                }
                            }

                            Rectangle {
                                width: 9
                                height: 9
                                radius: 4.5
                                anchors.centerIn: parent
                                color: waitingGuide.isIdleAlert
                                    ? Theme.toneColor(viewModel.statusTone)
                                    : (controlBar.autoplayPendingArm || controlBar.autoplayPaused ? Theme.amber : Theme.accent)
                                Behavior on color { ColorAnimation { duration: 150 } }
                            }
                        }

                        Text {
                            objectName: "idleHeroTitle"
                            Layout.fillWidth: true
                            text: waitingGuide.isIdleAlert
                                ? viewModel.statusTitle
                                : (page.autoplayEnabled
                                   ? "自动连打已就绪 · 等待大掼蛋发牌"
                                   : (viewModel.running
                                      ? "采集监听已开启 · 请进入大掼蛋牌桌"
                                      : "准备就绪 · 开启对局战术辅助"))
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: 17
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                        }
                    }

                    Text {
                        objectName: "idleHeroSubtitle"
                        Layout.fillWidth: true
                        text: waitingGuide.isIdleAlert
                            ? viewModel.statusDetail
                            : ((page.autoplayEnabled || viewModel.running)
                               ? "AI 推理引擎与本机采集已连接就绪，进入牌局发牌后自动切入实时牌桌视图。"
                               : "开启自动连打或辅助记牌后，进入微信大掼蛋经典场，发牌瞬间自动切入牌桌视图。")
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: 13
                        wrapMode: Text.WordWrap
                        lineHeight: 1.42
                    }
                }

                // Layer 2: 3-column readiness overview grid with refined hairline borders
                GridLayout {
                    Layout.fillWidth: true
                    columns: 3
                    columnSpacing: 8
                    rowSpacing: 8
                    uniformCellWidths: true

                    // Cell 1: AI Engine
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredWidth: 1
                        Layout.fillHeight: true
                        implicitHeight: idleCellModelCol.implicitHeight + 20
                        radius: Theme.radiusMd
                        color: Theme.inset
                        border.width: 1
                        border.color: Theme.lineSubtle

                        ColumnLayout {
                            id: idleCellModelCol
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.margins: 10
                            spacing: 4

                            Text {
                                text: "AI 引擎"
                                color: Theme.faint
                                font.family: Theme.family
                                font.pixelSize: 11
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6

                                Rectangle {
                                    width: 7
                                    height: 7
                                    radius: 3.5
                                    color: waitingGuide.modelReady
                                        ? Theme.accent
                                        : (waitingGuide.modelFailed
                                           ? Theme.danger
                                           : (viewModel.modelState === "loading" ? Theme.amber : Theme.faint))
                                }

                                Text {
                                    objectName: "idleModelStatusValue"
                                    Layout.fillWidth: true
                                    text: waitingGuide.modelReady
                                        ? "已就绪"
                                        : (waitingGuide.modelFailed
                                           ? "异常"
                                           : (viewModel.modelState === "loading" ? "加载中" : "待加载"))
                                    color: Theme.ink
                                    font.family: Theme.family
                                    font.pixelSize: 13
                                    font.weight: Font.DemiBold
                                    elide: Text.ElideRight
                                }
                            }
                        }
                    }

                    // Cell 2: Dual-PC Channel (reuses assistantPeerSyncBadge.chipLabel; clickable room switcher)
                    Rectangle {
                        id: idlePeerSyncCell
                        Layout.fillWidth: true
                        Layout.preferredWidth: 1
                        Layout.fillHeight: true
                        implicitHeight: idleCellPeerCol.implicitHeight + 20
                        radius: Theme.radiusMd
                        color: idlePeerCellMouse.containsMouse ? Theme.surfaceHover : Theme.inset
                        border.width: 1
                        border.color: idlePeerCellMouse.containsMouse ? Theme.line : Theme.lineSubtle
                        Behavior on color { ColorAnimation { duration: 120 } }

                        readonly property string displayLabel: {
                            if (!page.peerSyncData || !page.peerSyncData.configured) {
                                const err = String((page.peerSyncData && page.peerSyncData.last_error) ? page.peerSyncData.last_error : "")
                                return err.indexOf("preset_invalid") === 0 ? "双机预设异常" : "单机模式"
                            }
                            return assistantPeerSyncBadge.chipLabel.replace(/\s*·\s*/g, " · ")
                        }

                        ColumnLayout {
                            id: idleCellPeerCol
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.margins: 10
                            spacing: 4

                            Text {
                                text: "双机通道"
                                color: Theme.faint
                                font.family: Theme.family
                                font.pixelSize: 11
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6

                                Rectangle {
                                    width: 7
                                    height: 7
                                    radius: 3.5
                                    color: (!page.peerSyncData || !page.peerSyncData.configured)
                                        ? (String((page.peerSyncData && page.peerSyncData.last_error) || "") !== "" ? Theme.danger : Theme.faint)
                                        : assistantPeerSyncBadge.dotColor
                                }

                                Text {
                                    objectName: "idlePeerSyncValue"
                                    Layout.fillWidth: true
                                    text: idlePeerSyncCell.displayLabel
                                    color: Theme.ink
                                    font.family: Theme.family
                                    font.pixelSize: 13
                                    font.weight: Font.DemiBold
                                    elide: Text.ElideRight
                                }
                            }
                        }

                        MouseArea {
                            id: idlePeerCellMouse
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (page.peerSyncData && page.peerSyncData.configured)
                                    peerSyncRoomMenu.popup()
                                else if (viewModel && typeof viewModel.navigate === "function")
                                    viewModel.navigate("settings")
                            }
                        }

                        ToolTip.visible: idlePeerCellMouse.containsMouse && !peerSyncRoomMenu.visible
                        ToolTip.text: (page.peerSyncData && page.peerSyncData.configured)
                            ? ("当前双机状态：" + idlePeerSyncCell.displayLabel + "（点击快捷切换组队房号）")
                            : "当前为单机模式（点击前往设置查看双机协同配置）"
                    }

                    // Cell 3: Unified Auto-Play Strategy
                    Rectangle {
                        id: idleStrategyCell
                        Layout.fillWidth: true
                        Layout.preferredWidth: 1
                        Layout.fillHeight: true
                        implicitHeight: idleCellStrategyCol.implicitHeight + 20
                        radius: Theme.radiusMd
                        color: Theme.inset
                        border.width: 1
                        border.color: Theme.lineSubtle

                        ColumnLayout {
                            id: idleCellStrategyCol
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.margins: 10
                            spacing: 4

                            Text {
                                text: "连打策略"
                                color: Theme.faint
                                font.family: Theme.family
                                font.pixelSize: 11
                            }

                            Text {
                                objectName: "idleStrategyValue"
                                Layout.fillWidth: true
                                text: "持续连打 · 2×"
                                color: Theme.ink
                                font.family: Theme.family
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                                elide: Text.ElideRight
                            }
                        }

                        HoverHandler { id: idleStrategyHover }
                        ToolTip.visible: idleStrategyHover.hovered
                        ToolTip.text: "强牌2× · 自动队长（对局中点自动开关可预约局末停，按 F9 随时急停）"
                    }
                }

                // Layer 3: Subtle hairline divider + compact 30px tonal/slate capsule action footer
                ColumnLayout {
                    visible: !viewModel.demoMode
                    Layout.fillWidth: true
                    spacing: 11

                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 1
                        color: Theme.lineSubtle
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        // Primary Tonal Emerald Glass Capsule (auto-sized, never full-width solid block)
                        Button {
                            id: idleAutoplayHeroBtn
                            objectName: "idleAutoplayHeroButton"
                            visible: !!page.autoplaySession && !viewModel.demoMode
                            padding: 0
                            leftPadding: 0
                            rightPadding: 0
                            topPadding: 0
                            bottomPadding: 0
                            implicitHeight: 30
                            implicitWidth: apBtnRow.implicitWidth + 26
                            enabled: page.autoplayEnabled || controlBar.autoplayPendingArm || (!viewModel.busy && !viewModel.demoMode)
                            hoverEnabled: true
                            focusPolicy: Qt.StrongFocus
                            text: page.autoplayEnabled
                                ? "关闭自动 (F9)"
                                : (controlBar.autoplayPendingArm
                                   ? "启动中 · 取消"
                                   : "开启自动连打")
                            Accessible.role: Accessible.Button
                            Accessible.name: text
                            opacity: enabled ? 1.0 : 0.55

                            contentItem: Item {
                                RowLayout {
                                    id: apBtnRow
                                    anchors.centerIn: parent
                                    spacing: 6

                                    Rectangle {
                                        width: 6
                                        height: 6
                                        radius: page.autoplayEnabled ? 1.5 : 3
                                        color: !idleAutoplayHeroBtn.enabled
                                            ? Theme.faint
                                            : (controlBar.autoplayPendingArm ? Theme.amber : Theme.accent)
                                    }

                                    Text {
                                        text: idleAutoplayHeroBtn.text
                                        font.family: Theme.family
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                        color: !idleAutoplayHeroBtn.enabled
                                            ? Theme.muted
                                            : (controlBar.autoplayPendingArm ? Theme.amber : Theme.accent)
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                }
                            }

                            background: Rectangle {
                                radius: Theme.radiusPill
                                color: !idleAutoplayHeroBtn.enabled
                                    ? Theme.inset
                                    : (controlBar.autoplayPendingArm
                                       ? (idleAutoplayHeroBtn.hovered
                                          ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, Theme.dark ? 0.24 : 0.18)
                                          : Theme.amberSoft)
                                       : (idleAutoplayHeroBtn.down
                                          ? Theme.accentSoft
                                          : (idleAutoplayHeroBtn.hovered
                                             ? (Theme.dark ? "#173D35" : "#D5F2E9")
                                             : Theme.accentSoft)))
                                border.width: idleAutoplayHeroBtn.visualFocus ? 1.5 : 1
                                border.color: idleAutoplayHeroBtn.visualFocus
                                    ? Theme.accent
                                    : (controlBar.autoplayPendingArm
                                       ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, idleAutoplayHeroBtn.hovered ? 0.72 : 0.48)
                                       : Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, idleAutoplayHeroBtn.hovered ? 0.72 : 0.45))
                                Behavior on color { ColorAnimation { duration: 120 } }
                                Behavior on border.color { ColorAnimation { duration: 120 } }
                            }

                            ToolTip.visible: hovered
                            ToolTip.text: autoplayBar.unifiedPresetTooltip
                            onClicked: page.triggerAutoplayToggle()
                        }

                        // Secondary Neutral Slate Ghost Capsule (no amber/yellow clash when running)
                        Button {
                            id: idleCaptureHeroBtn
                            objectName: "idleCaptureHeroButton"
                            visible: !viewModel.demoMode
                            padding: 0
                            leftPadding: 0
                            rightPadding: 0
                            topPadding: 0
                            bottomPadding: 0
                            implicitHeight: 30
                            implicitWidth: capBtnRow.implicitWidth + 24
                            enabled: !viewModel.busy
                            hoverEnabled: true
                            focusPolicy: Qt.StrongFocus
                            text: viewModel.running ? "停止采集" : "仅开记牌推荐"
                            Accessible.role: Accessible.Button
                            Accessible.name: text
                            opacity: enabled ? 1.0 : 0.55

                            contentItem: Item {
                                RowLayout {
                                    id: capBtnRow
                                    anchors.centerIn: parent
                                    spacing: 6

                                    Rectangle {
                                        visible: !!viewModel.running
                                        width: 6
                                        height: 6
                                        radius: 1.5
                                        color: idleCaptureHeroBtn.hovered ? Theme.ink : Theme.muted
                                    }

                                    Text {
                                        text: idleCaptureHeroBtn.text
                                        font.family: Theme.family
                                        font.pixelSize: 12
                                        font.weight: Font.Medium
                                        color: viewModel.running
                                            ? (idleCaptureHeroBtn.hovered ? Theme.ink : Theme.muted)
                                            : Theme.ink
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                }
                            }

                            background: Rectangle {
                                radius: Theme.radiusPill
                                color: idleCaptureHeroBtn.down
                                    ? Theme.inset
                                    : (idleCaptureHeroBtn.hovered ? Theme.surfaceHover : Theme.inset)
                                border.width: idleCaptureHeroBtn.visualFocus ? 1.5 : 1
                                border.color: idleCaptureHeroBtn.visualFocus
                                    ? Theme.accent
                                    : (idleCaptureHeroBtn.hovered ? Theme.muted : Theme.line)
                                Behavior on color { ColorAnimation { duration: 120 } }
                                Behavior on border.color { ColorAnimation { duration: 120 } }
                            }

                            ToolTip.visible: hovered
                            ToolTip.text: viewModel.running
                                ? "停止本机对局采集并恢复代理"
                                : "仅开启本机抓包记牌与 AI 出牌推荐（不自动代点出牌）"
                            onClicked: {
                                if (viewModel.running)
                                    viewModel.request_stop()
                                else
                                    page.startClicked()
                            }
                        }

                        Item { Layout.fillWidth: true }

                        // Inline lightweight ghost demo trigger on right edge
                        Button {
                            id: inlineDemoBtn
                            objectName: "demoButton"
                            visible: !viewModel.demoMode
                            padding: 0
                            leftPadding: 0
                            rightPadding: 0
                            topPadding: 0
                            bottomPadding: 0
                            implicitHeight: 28
                            implicitWidth: inlineDemoLbl.implicitWidth + 16
                            hoverEnabled: true
                            focusPolicy: Qt.StrongFocus
                            text: "先看看界面 ›"
                            Accessible.role: Accessible.Button
                            Accessible.name: "先看看界面"
                            onClicked: viewModel.enable_demo()

                            contentItem: Text {
                                id: inlineDemoLbl
                                text: inlineDemoBtn.text
                                font.family: Theme.family
                                font.pixelSize: 12
                                font.weight: Font.Medium
                                color: inlineDemoBtn.hovered ? Theme.ink : Theme.muted
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                                Behavior on color { ColorAnimation { duration: 120 } }
                            }

                            background: Rectangle {
                                radius: Theme.radiusPill
                                color: inlineDemoBtn.down
                                    ? Theme.inset
                                    : (inlineDemoBtn.hovered ? Theme.surfaceHover : "transparent")
                                border.width: inlineDemoBtn.visualFocus ? 1.5 : 0
                                border.color: Theme.accent
                                Behavior on color { ColorAnimation { duration: 120 } }
                            }
                        }
                    }
                }
            }
        }

        // SMART CARD COUNTER (combat high-to-low order, two-zone poker headers)
        CardCounter {
            objectName: "mainCardCounter"
            visible: viewModel.running || viewModel.boardAvailable
            Layout.fillWidth: true
            entries: viewModel.cardCounter || []
            unseenTotal: viewModel.counterPublicRemainingTotal || 0
            split: true
            compact: page.tight
            activeTurn: viewModel.myTurn
            showDuoToggle: !!(viewModel && !viewModel.demoMode && typeof viewModel.set_counter_exclude_partner === "function")
            duoModeEnabled: !!(viewModel && viewModel.counterExcludePartner)
            duoModeActive: !!(viewModel && viewModel.counterExcludingPartnerActive)
            onDuoToggleClicked: {
                if (viewModel && typeof viewModel.set_counter_exclude_partner === "function")
                    viewModel.set_counter_exclude_partner(!duoModeEnabled)
            }
            roundSummary: viewModel.boardAvailable ?
                "打 " + (viewModel.displayLevel === 1 ? "A" : viewModel.displayLevel === 11 ? "J" : viewModel.displayLevel === 12 ? "Q" : viewModel.displayLevel === 13 ? "K" : String(viewModel.displayLevel))
                + " · 第 " + Math.max(1, viewModel.tableTrick) + " 轮 · "
                + (page.settled ? "已结算" : !viewModel.seatConfirmed ? "座位待确认" : viewModel.myTurn ? "轮到你" : viewModel.turnLabel) : ""
        }

        // Primary tactical play area: Hero Advice + Four Seats -> Single-Row Overlapped Hand at Bottom
        GridLayout {
            id: play
            visible: viewModel.boardAvailable
            Layout.fillWidth: true
            columns: page.panelColumns
            rowSpacing: page.spacingUnit
            columnSpacing: page.spacingUnit
            uniformCellWidths: true

            // HERO RECOMMENDATION CARD
            Rectangle {
                id: advicePanel
                objectName: "mainAdvicePanel"
                Layout.fillWidth: true
                Layout.fillHeight: page.panelColumns > 1
                Layout.row: 0
                Layout.column: 0
                implicitHeight: adviceContent.implicitHeight + page.panelPadding * 2
                radius: page.tight ? Theme.radiusMd : Theme.radiusLg
                gradient: Gradient {
                    GradientStop { position: 0.0; color: viewModel.adviceVisible ? Theme.heroStart : Theme.panel }
                    GradientStop { position: 1.0; color: viewModel.adviceVisible ? Theme.heroEnd : Theme.panel }
                }
                border.width: 1
                border.color: viewModel.adviceVisible ? Theme.heroBorder : Theme.lineSubtle

                ColumnLayout {
                    id: adviceContent
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: page.panelPadding
                    spacing: page.tight ? 2 : 5

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: "当前建议"
                            color: viewModel.adviceVisible ? Theme.heroInk : Theme.ink
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 11 : 14
                            font.weight: Font.DemiBold
                        }
                        Rectangle {
                            visible: viewModel.adviceVisible && viewModel.adviceCandidates.length > 0 && !!(viewModel.adviceCandidates[0].claimText)
                            implicitHeight: page.tight ? 15 : 18
                            implicitWidth: heroClaimTxt.implicitWidth + 10
                            radius: Theme.radiusPill
                            color: Theme.amberSoft
                            border.width: 1
                            border.color: Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.55)
                            Text {
                                id: heroClaimTxt
                                anchors.centerIn: parent
                                text: (viewModel.adviceCandidates.length > 0 && viewModel.adviceCandidates[0].claimText) || ""
                                color: Theme.amber
                                font.family: Theme.family
                                font.pixelSize: page.tight ? 9 : 10
                                font.bold: true
                            }
                        }
                        Item { Layout.fillWidth: true }
                        Text {
                            visible: viewModel.adviceVisible && Number(viewModel.adviceElapsedMs || 0) > 0
                            text: Math.round(Number(viewModel.adviceElapsedMs || 0)) + " ms"
                            color: Theme.heroMuted
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 9 : 11
                        }
                    }

                    Text {
                        objectName: "mainAdviceMessage"
                        visible: !viewModel.adviceVisible
                        Layout.fillWidth: true
                        text: viewModel.phase === "thinking" ? "正在计算最优策略…"
                            : (viewModel.adviceSubtitle || viewModel.statusDetail)
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: page.tight ? 11 : 12
                        wrapMode: Text.WordWrap
                    }

                    GridLayout {
                        id: suggestions
                        objectName: "visibleAdviceCandidates"
                        visible: viewModel.adviceVisible
                        Layout.fillWidth: true
                        readonly property int alternatives: Math.max(1, viewModel.adviceCandidates.length - 1)
                        readonly property int capacity: Math.max(1, Math.floor(
                            (width + columnSpacing) / (bodyFont.height * (page.tight ? 7 : 10) + columnSpacing)
                        ))
                        columns: Math.ceil(alternatives / Math.ceil(alternatives / capacity))
                        uniformCellWidths: true
                        rowSpacing: page.tight ? 2 : 4
                        columnSpacing: page.tight ? 3 : 5

                        Repeater {
                            model: viewModel.adviceVisible ? viewModel.adviceCandidates : []
                            Rectangle {
                                id: candidate
                                required property var modelData
                                required property int index
                                objectName: "adviceCandidate-" + index
                                Layout.fillWidth: true
                                Layout.row: index === 0 ? 0 : 1 + Math.floor((index - 1) / suggestions.columns)
                                Layout.column: index === 0 ? 0 : (index - 1) % suggestions.columns
                                Layout.columnSpan: index === 0 ? suggestions.columns : 1
                                Layout.alignment: Qt.AlignTop
                                readonly property int innerPadding: page.tight ? 2 : (index === 0 ? 3 : 5)
                                readonly property bool chosen: index === page.activeCandidateIndex
                                implicitHeight: candidateContent.implicitHeight + innerPadding * 2
                                radius: page.tight ? 4 : Theme.radiusMd
                                color: index === 0
                                    ? "transparent"
                                    : (chosen
                                        ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.16)
                                        : (Theme.dark ? Theme.inset : Qt.rgba(0.04, 0.12, 0.15, 0.34)))
                                border.width: index === 0
                                    ? ((!chosen && candidateMouse.containsMouse) ? 1 : 0)
                                    : ((chosen || candidateMouse.containsMouse) ? 1 : 0)
                                border.color: chosen
                                    ? Theme.accent
                                    : Qt.rgba(Theme.heroMuted.r, Theme.heroMuted.g, Theme.heroMuted.b, 0.35)
                                activeFocusOnTab: true
                                Accessible.role: page.canChoose ? Accessible.RadioButton : Accessible.StaticText
                                Accessible.name: "候选 " + (index + 1) + " " + modelData.kind
                                Accessible.checked: chosen

                                function choose() {
                                    page.selectedVectorCandidate = index
                                    if (page.canChoose)
                                        page.livePresenter.choose_candidate(index)
                                }
                                Accessible.onPressAction: choose()
                                Keys.onSpacePressed: choose()
                                Keys.onReturnPressed: choose()

                                ColumnLayout {
                                    id: candidateContent
                                    anchors.top: parent.top
                                    anchors.left: parent.left
                                    anchors.right: parent.right
                                    anchors.margins: candidate.innerPadding
                                    spacing: page.tight ? 1 : 3

                                    // Primary recommendation (#1) puts a stacked [首选]+kind column on the left and
                                    // large 52x70px cards beside it (nearly 3x area while preserving zero-scroll 680px budget);
                                    // secondary alternatives stay compact inline so 27-card + Top-5 fits without scrolling.
                                    GridLayout {
                                        Layout.fillWidth: true
                                        readonly property bool isHeroLarge: candidate.index === 0 && !page.tight
                                        readonly property bool fitsInline: candidate.index === 0
                                            || candidate.modelData.cards.length === 0
                                            || width >= candidateLabelRow.implicitWidth + 6 + candidate.modelData.cards.length * (page.tight ? 14 : 18)
                                        columns: fitsInline ? 2 : 1
                                        rowSpacing: 1
                                        columnSpacing: page.tight ? 4 : (isHeroLarge ? 10 : 7)

                                        GridLayout {
                                            id: candidateLabelRow
                                            columns: (candidate.index === 0 && !page.tight && candidate.modelData.cards.length > 0) ? 1 : 3
                                            rowSpacing: 4
                                            columnSpacing: 5
                                            Layout.fillWidth: parent.columns === 1 || candidate.modelData.cards.length === 0
                                            Layout.alignment: (candidate.index === 0 && !page.tight) ? Qt.AlignVCenter : Qt.AlignBaseline
                                            Rectangle {
                                                visible: candidate.index === 0
                                                implicitHeight: page.tight ? 14 : 20
                                                implicitWidth: topTag.implicitWidth + (page.tight ? 7 : 10)
                                                radius: Theme.radiusPill
                                                color: Theme.accent
                                                Text {
                                                    id: topTag
                                                    anchors.centerIn: parent
                                                    text: "首选"
                                                    color: Theme.accentText
                                                    font.family: Theme.family
                                                    font.pixelSize: page.tight ? 9 : 11
                                                    font.bold: true
                                                }
                                            }
                                            Text {
                                                id: candidateLabel
                                                text: (candidate.index === 0 ? "" : ("#" + (candidate.index + 1) + " "))
                                                    + (candidate.index === 0 && candidate.modelData.pass ? "建议过牌" : candidate.modelData.kind)
                                                color: candidate.index === 0 ? Theme.heroInk : (candidate.chosen ? Theme.accent : Theme.heroMuted)
                                                font.family: Theme.family
                                                font.pixelSize: page.tight ? 10 : (candidate.index === 0 ? 16 : 11)
                                                font.weight: candidate.index === 0 ? Font.Bold : Font.DemiBold
                                                elide: Text.ElideRight
                                            }
                                            Text {
                                                visible: candidate.index > 0 && !!(candidate.modelData.claimText)
                                                text: candidate.modelData.claimText || ""
                                                color: Theme.amber
                                                font.family: Theme.family
                                                font.pixelSize: 10
                                                elide: Text.ElideRight
                                            }
                                        }

                                        Flow {
                                            id: candidateCards
                                            objectName: candidate.index === 0 ? "currentRecommendationFlow" : "candidateCards-" + candidate.index
                                            visible: candidate.modelData.cards.length > 0
                                            Layout.fillWidth: true
                                            Layout.alignment: Qt.AlignVCenter
                                            spacing: page.tight ? 2 : (candidate.index === 0 ? 5 : 3)
                                            readonly property int cardCount: Math.max(1, candidate.modelData.cards.length)
                                            readonly property bool tallHero: page.height >= (page.showPartnerHand && page.width < 480 ? 740 : 660)
                                            readonly property int desiredWidth: page.tight
                                                ? 15
                                                : (candidate.index === 0 ? (tallHero ? 54 : 46) : 21)
                                            readonly property int minWidth: page.tight
                                                ? 13
                                                : (candidate.index === 0 ? 30 : 16)
                                            readonly property int singleRowCap: candidate.index === 0 ? Math.min(cardCount, 8) : cardCount
                                            readonly property int tileWidth: Math.max(minWidth, Math.min(
                                                desiredWidth, Math.floor((width + spacing) / singleRowCap - spacing)
                                            ))
                                            Repeater {
                                                model: candidate.modelData.cards
                                                CardFace {
                                                    required property var modelData
                                                    cardData: modelData
                                                    displayWidth: candidateCards.tileWidth
                                                    displayHeight: Math.round(displayWidth * (page.tight ? 1.25 : (candidateCards.tallHero ? 1.35 : 1.30)))
                                                }
                                            }
                                        }
                                    }
                                }

                                ToolTip.visible: candidateMouse.containsMouse && modelData.score !== null && modelData.score !== undefined
                                ToolTip.text: modelData.scoreLabel + " " + Number(modelData.score).toFixed(4)
                                MouseArea {
                                    id: candidateMouse
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    acceptedButtons: Qt.LeftButton
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: candidate.choose()
                                }
                            }
                        }
                    }
                }
            }

            // FOUR-SEAT COMPACT BOARD (with floating popup trick history pill!)
            Rectangle {
                id: publicGameBoard
                objectName: "publicGameBoard"
                Layout.fillWidth: true
                Layout.fillHeight: page.panelColumns > 1
                Layout.row: page.panelColumns > 1 ? 0 : 1
                Layout.column: page.panelColumns - 1
                implicitHeight: boardContent.implicitHeight + page.panelPadding * 2
                radius: page.tight ? Theme.radiusMd : Theme.radiusLg
                color: Theme.panel
                border.color: Theme.lineSubtle

                ColumnLayout {
                    id: boardContent
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: page.panelPadding
                    spacing: page.tight ? 2 : 6
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: "四家出牌"
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 11 : 13
                            font.weight: Font.DemiBold
                        }
                        Text {
                            visible: page.leadSummary !== ""
                            text: page.leadSummary
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 10 : 11
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                        }
                        Item { visible: page.leadSummary === ""; Layout.fillWidth: true }

                        // On-demand floating trick history badge (never stretches page height!)
                        Rectangle {
                            id: historyDrawer
                            objectName: "handHistoryDrawer"
                            visible: viewModel.boardAvailable && page.historyItems.length > 0 && !page.tight
                            implicitHeight: 20
                            implicitWidth: historyBadgeTxt.implicitWidth + 12
                            radius: Theme.radiusPill
                            color: page.historyExpanded ? Theme.accentSoft : (historyBadgeMouse.containsMouse ? Theme.surfaceHover : Theme.inset)
                            border.width: 1
                            border.color: page.historyExpanded ? Theme.accent : Theme.lineSubtle

                            Text {
                                id: historyBadgeTxt
                                anchors.centerIn: parent
                                text: "流水 " + page.historyItems.length + (page.historyExpanded ? " ×" : " ›")
                                color: page.historyExpanded ? Theme.accent : Theme.muted
                                font.family: Theme.family
                                font.pixelSize: 11
                                font.weight: Font.Medium
                            }

                            MouseArea {
                                id: historyBadgeMouse
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: page.historyExpanded = !page.historyExpanded
                            }

                            Popup {
                                id: historyPopup
                                visible: page.historyExpanded && page.historyItems.length > 0
                                x: Math.min(0, historyDrawer.width - width)
                                y: historyDrawer.height + 4
                                width: Math.min(320, Math.max(220, publicGameBoard.width - 16))
                                padding: 10
                                closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutsideParent
                                onClosed: {
                                    if (page.historyExpanded)
                                        page.historyExpanded = false
                                }
                                background: Rectangle {
                                    radius: Theme.radiusMd
                                    color: Theme.panelElevated
                                    border.width: 1
                                    border.color: Theme.line
                                }
                                contentItem: ColumnLayout {
                                    spacing: 4
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text {
                                            text: "本局最近出牌流水"
                                            color: Theme.ink
                                            font.family: Theme.family
                                            font.pixelSize: 12
                                            font.weight: Font.DemiBold
                                            Layout.fillWidth: true
                                        }
                                        Text {
                                            text: "共 " + page.historyItems.length + " 手"
                                            color: Theme.faint
                                            font.family: Theme.family
                                            font.pixelSize: 10
                                        }
                                    }
                                    Repeater {
                                        model: page.historyExpanded ? page.historyItems.slice(0, 12) : []
                                        RowLayout {
                                            required property var modelData
                                            Layout.fillWidth: true
                                            spacing: 6
                                            Text {
                                                text: "R" + modelData.trick
                                                color: Theme.faint
                                                font.family: Theme.family
                                                font.pixelSize: 10
                                                Layout.preferredWidth: 24
                                            }
                                            Text {
                                                text: modelData.name
                                                color: modelData.isSelf ? Theme.accent : Theme.ink
                                                font.family: Theme.family
                                                font.pixelSize: 11
                                                font.weight: modelData.isSelf ? Font.DemiBold : Font.Normal
                                                Layout.preferredWidth: 34
                                            }
                                            Text {
                                                Layout.fillWidth: true
                                                text: modelData.cardText
                                                color: modelData.kind === "pass" ? Theme.amber : Theme.muted
                                                font.family: Theme.family
                                                font.pixelSize: 11
                                                elide: Text.ElideRight
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    SeatPlayRows {
                        id: overviewSeats
                        objectName: "gameOverviewSeats"
                        Layout.fillWidth: true
                        rows: viewModel.displaySeatRows || []
                        readonly property bool compactBoard: page.tight
                            || page.height < (page.showPartnerHand ? 820 : 730)
                            || page.panelColumns > 1
                        compact: compactBoard
                        inlineCards: compactBoard
                        inlineColumns: width >= bodyFont.height * 22 ? 2 : 1
                        seatTiles: true
                        rowPadding: page.tight ? 3 : (compactBoard ? 5 : 8)
                    }
                }
            }

            // TEAMMATE HAND STRIP (opt-in E2EE dual sync ONLY; sits directly above my hand)
            Rectangle {
                id: partnerHandPanel
                objectName: "partnerHandPanel"
                visible: page.showPartnerHand
                Layout.fillWidth: true
                Layout.row: page.panelColumns === 3 ? 1 : (page.panelColumns === 2 ? 1 : 2)
                Layout.column: 0
                Layout.columnSpan: page.panelColumns
                implicitHeight: partnerHandContent.implicitHeight + page.panelPadding * 2
                radius: page.tight ? Theme.radiusMd : Theme.radiusLg
                color: Theme.panel
                border.width: 1
                border.color: (page.partnerHandMeta && page.partnerHandMeta.synced)
                    ? Qt.rgba(Theme.info.r, Theme.info.g, Theme.info.b, 0.55)
                    : Theme.lineSubtle

                ColumnLayout {
                    id: partnerHandContent
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: page.panelPadding
                    spacing: page.tight ? 2 : 5

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Rectangle {
                            width: 7; height: 7; radius: 3.5
                            color: (page.partnerHandMeta && page.partnerHandMeta.synced) ? Theme.info : Theme.faint
                        }
                        Text {
                            text: "队友手牌（" + String((page.partnerHandMeta && page.partnerHandMeta.seat_label) ? page.partnerHandMeta.seat_label : "对家") + "）"
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 11 : 13
                            font.weight: Font.DemiBold
                        }
                        Rectangle {
                            visible: String((page.partnerHandMeta && page.partnerHandMeta.status_text) ? page.partnerHandMeta.status_text : "") !== ""
                            implicitHeight: page.tight ? 15 : 18
                            implicitWidth: partnerStatusLbl.implicitWidth + 10
                            radius: Theme.radiusPill
                            color: (page.partnerHandMeta && page.partnerHandMeta.synced) ? Theme.infoSoft : Theme.inset
                            Text {
                                id: partnerStatusLbl
                                objectName: "partnerHandStatusText"
                                anchors.centerIn: parent
                                text: String((page.partnerHandMeta && page.partnerHandMeta.status_text) ? page.partnerHandMeta.status_text : "")
                                color: (page.partnerHandMeta && page.partnerHandMeta.synced) ? Theme.info : Theme.muted
                                font.family: Theme.family
                                font.pixelSize: page.tight ? 9 : 10
                                font.weight: Font.DemiBold
                                textFormat: Text.PlainText
                            }
                        }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            implicitHeight: page.tight ? 16 : 20
                            implicitWidth: partnerCountTxt.implicitWidth + (page.tight ? 8 : 10)
                            radius: Theme.radiusPill
                            color: Theme.inset
                            Text {
                                id: partnerCountTxt
                                objectName: "partnerHandCountText"
                                anchors.centerIn: parent
                                text: Number((page.partnerHandMeta && page.partnerHandMeta.count !== undefined) ? page.partnerHandMeta.count : page.partnerHandCards.length) + " 张"
                                color: Theme.muted
                                font.family: Theme.family
                                font.pixelSize: page.tight ? 9 : 11
                                font.weight: Font.Medium
                            }
                        }
                    }

                    Text {
                        objectName: "partnerHandPlaceholder"
                        visible: page.partnerHandCards.length === 0
                        Layout.fillWidth: true
                        text: (page.partnerHandMeta && String(page.partnerHandMeta.status || "") === "finished")
                            ? "队友已出完手牌"
                            : "等待队友端通过加密通道同步手牌…"
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: page.tight ? 10 : 11
                        textFormat: Text.PlainText
                    }

                    Item {
                        id: partnerHandHost
                        visible: page.partnerHandCards.length > 0
                        Layout.fillWidth: true
                        implicitHeight: partnerHand.implicitHeight

                        Item {
                            id: partnerHand
                            objectName: "partnerHandFlow"
                            anchors.horizontalCenter: parent.horizontalCenter
                            anchors.verticalCenter: parent.verticalCenter
                            readonly property var handCards: page.partnerHandCards || []
                            readonly property int cardHeight: page.tight ? 30 : (page.height < 760 ? 44 : 48)
                            readonly property int cardWidth: page.tight ? 22 : (page.height < 760 ? 34 : 36)
                            readonly property int availWidth: Math.max(cardWidth, partnerHandContent.width)
                            readonly property var fanMetrics: {
                                const cards = handCards
                                const n = cards.length
                                const cw = cardWidth
                                const aw = availWidth
                                if (n <= 0)
                                    return {xs: [], exposed: [], totalWidth: cw}
                                if (n === 1)
                                    return {xs: [0], exposed: [cw], totalWidth: cw}
                                let breaks = 0
                                for (let i = 1; i < n; ++i) {
                                    if (String(cards[i].rank) !== String(cards[i - 1].rank))
                                        breaks += 1
                                }
                                const baseGap = page.tight ? 1 : 3
                                const minSpine = page.tight ? 10 : 14
                                const gGap = ((aw - cw - breaks * baseGap) / (n - 1) >= minSpine) ? baseGap : 0
                                const maxStep = page.tight ? 16 : 24
                                const rawStep = (aw - cw - breaks * gGap) / (n - 1)
                                const step = Math.max(6, Math.min(maxStep, rawStep))
                                const xs = [0]
                                let cur = 0
                                for (let i = 1; i < n; ++i) {
                                    const extra = String(cards[i].rank) !== String(cards[i - 1].rank) ? gGap : 0
                                    cur += step + extra
                                    xs.push(Math.round(cur))
                                }
                                const totalW = xs[n - 1] + cw
                                const exposed = []
                                for (let i = 0; i < n - 1; ++i)
                                    exposed.push(Math.max(9, xs[i + 1] - xs[i]))
                                exposed.push(cw)
                                return {xs: xs, exposed: exposed, totalWidth: totalW}
                            }
                            width: Math.min(availWidth, fanMetrics.totalWidth)
                            height: implicitHeight
                            implicitWidth: width
                            implicitHeight: cardHeight

                            Repeater {
                                model: Math.max(27, partnerHand.handCards.length)
                                CardFace {
                                    required property int index
                                    objectName: "partnerHandCard-" + index
                                    visible: index < partnerHand.handCards.length
                                    x: visible && index < partnerHand.fanMetrics.xs.length ? partnerHand.fanMetrics.xs[index] : 0
                                    y: 0
                                    z: index
                                    overlapped: true
                                    suppressLiftTransform: true
                                    exposedWidth: visible && index < partnerHand.fanMetrics.exposed.length ? partnerHand.fanMetrics.exposed[index] : partnerHand.cardWidth
                                    cardData: visible
                                        ? partnerHand.handCards[index]
                                        : ({rank: "", suit: "", red: false, wild: false, joker: false, label: "", code: -1})
                                    highlighted: false
                                    displayWidth: partnerHand.cardWidth
                                    displayHeight: partnerHand.cardHeight
                                }
                            }
                        }
                    }
                }
            }

            // TENCENT DAGUANDAN STYLE SINGLE-ROW OVERLAPPED HAND STRIP (pinned at bottom of table!)
            Rectangle {
                id: handPanel
                objectName: "mainHandPanel"
                visible: page.hasHand
                Layout.fillWidth: true
                Layout.fillHeight: page.panelColumns === 3 && !page.showPartnerHand
                Layout.row: page.panelColumns === 3
                    ? (page.showPartnerHand ? 2 : 0)
                    : (page.panelColumns === 2 ? (page.showPartnerHand ? 2 : 1) : (page.showPartnerHand ? 3 : 2))
                Layout.column: (page.panelColumns === 3 && !page.showPartnerHand) ? 1 : 0
                Layout.columnSpan: (page.panelColumns === 2 || (page.panelColumns === 3 && page.showPartnerHand)) ? page.panelColumns : 1
                implicitHeight: handContent.implicitHeight + page.panelPadding * 2
                radius: page.tight ? Theme.radiusMd : Theme.radiusLg
                color: Theme.panel
                border.color: Theme.lineSubtle

                ColumnLayout {
                    id: handContent
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: page.panelPadding
                    spacing: page.tight ? 2 : 5

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: page.showLiveHand ? "窗口手牌核对" : (viewModel.seatConfirmed ? "我的手牌" : "收到的手牌")
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 11 : 13
                            font.weight: Font.DemiBold
                            Layout.fillWidth: !page.canChoose
                        }
                        Text {
                            objectName: "liveHandStatus"
                            visible: page.canChoose
                            Layout.fillWidth: true
                            text: !page.showLiveHand ? (page.liveReading.message || "")
                                : (page.liveReading.status === "pass" ? "建议过牌" : "蓝框目标 " + page.liveReading.target_slots.length)
                                  + " · 绿框已选 " + page.liveReading.selected_slots.length
                            color: page.showLiveHand ? Theme.accent : Theme.muted
                            font.family: Theme.family
                            font.pixelSize: page.tight ? 10 : 11
                            elide: Text.ElideRight
                        }

                        // Contextual hand-issue mark pill (out of top toolbar, right next to hand!)
                        ActionButton {
                            id: markButton
                            objectName: "markHandCaseButton"
                            visible: viewModel.running && !viewModel.demoMode
                            text: "标记"
                            font.pixelSize: page.tight ? 9 : 11
                            subtle: true
                            implicitHeight: page.tight ? 16 : 20
                            horizontalPadding: page.tight ? 5 : 7
                            ToolTip.visible: hovered
                            ToolTip.text: viewModel.handCaseFeedback || "保存最近的手牌识别问题"
                            onClicked: viewModel.request_mark_hand_case()
                        }

                        Rectangle {
                            implicitHeight: page.tight ? 16 : 20
                            implicitWidth: handCountTxt.implicitWidth + (page.tight ? 8 : 10)
                            radius: Theme.radiusPill
                            color: Theme.inset
                            Text {
                                id: handCountTxt
                                anchors.centerIn: parent
                                text: (viewModel.displayHandCards || []).length + " 张"
                                color: Theme.muted
                                font.family: Theme.family
                                font.pixelSize: page.tight ? 9 : 11
                                font.weight: Font.Medium
                            }
                        }
                    }

                    Item {
                        id: handStripHost
                        Layout.fillWidth: true
                        readonly property int expectedLiveHeight: {
                            if (!page.livePresenter || !viewModel.myTurn || !viewModel.adviceVisible)
                                return 0
                            const cnt = (viewModel.displayHandCards || []).length
                            if (cnt <= 0) return 0
                            const g = page.tight ? 2 : 4
                            const dw = page.tight ? 20 : 31
                            const w = Math.max(1, handContent.width)
                            const cap = Math.max(1, Math.floor((w + g) / (dw + g)))
                            const cols = Math.max(1, Math.ceil(cnt / Math.max(1, Math.ceil(cnt / cap))))
                            const rows = Math.max(1, Math.ceil(cnt / cols))
                            const th = page.tight ? 28 : 49
                            return rows * th + (rows - 1) * g
                        }
                        implicitHeight: Math.max(
                            page.showLiveHand ? liveStrip.implicitHeight : hand.implicitHeight,
                            expectedLiveHeight
                        )

                        LiveHandStrip {
                            id: liveStrip
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            visible: page.showLiveHand
                            reading: page.liveReading
                            previewUrl: page.showLiveHand ? page.livePresenter.previewUrl : ""
                            compact: page.tight
                            onVisibleChanged: page.scheduleDisplay()
                            onDisplayChanged: page.scheduleDisplay()
                        }

                        // Single-Row Overlapped Poker Strip (1..27 cards always on 1 horizontal line!)
                        Item {
                            id: hand
                            objectName: "displayHandFlow"
                            anchors.horizontalCenter: parent.horizontalCenter
                            anchors.verticalCenter: parent.verticalCenter
                            visible: !page.showLiveHand
                            readonly property var handCards: viewModel.displayHandCards || []
                            readonly property int cardCount: Math.max(1, handCards.length)
                            readonly property int cardHeight: page.tight ? 34 : (page.showPartnerHand && page.height < 760 ? 50 : 58)
                            readonly property int cardWidth: page.tight ? 24 : (page.showPartnerHand && page.height < 760 ? 38 : 42)
                            readonly property int liftOffset: page.tight ? 4 : (page.showPartnerHand && page.height < 760 ? 7 : 10)
                            readonly property int availWidth: Math.max(cardWidth, handContent.width)
                            readonly property var fanMetrics: {
                                const cards = handCards
                                const n = cards.length
                                const cw = cardWidth
                                const aw = availWidth
                                if (n <= 0)
                                    return {xs: [], exposed: [], totalWidth: cw}
                                if (n === 1)
                                    return {xs: [0], exposed: [cw], totalWidth: cw}
                                let breaks = 0
                                for (let i = 1; i < n; ++i) {
                                    if (String(cards[i].rank) !== String(cards[i - 1].rank))
                                        breaks += 1
                                }
                                const baseGap = page.tight ? 1 : 3
                                const minSpine = page.tight ? 10 : 15
                                const gGap = ((aw - cw - breaks * baseGap) / (n - 1) >= minSpine) ? baseGap : 0
                                const maxStep = page.tight ? 18 : 28
                                const rawStep = (aw - cw - breaks * gGap) / (n - 1)
                                const step = Math.max(6, Math.min(maxStep, rawStep))
                                const xs = [0]
                                let cur = 0
                                for (let i = 1; i < n; ++i) {
                                    const extra = String(cards[i].rank) !== String(cards[i - 1].rank) ? gGap : 0
                                    cur += step + extra
                                    xs.push(Math.round(cur))
                                }
                                const totalW = xs[n - 1] + cw
                                const exposed = []
                                for (let i = 0; i < n - 1; ++i)
                                    exposed.push(Math.max(9, xs[i + 1] - xs[i]))
                                exposed.push(cw)
                                return {xs: xs, exposed: exposed, totalWidth: totalW}
                            }
                            width: Math.min(availWidth, fanMetrics.totalWidth)
                            height: implicitHeight
                            implicitWidth: width
                            implicitHeight: cardHeight + liftOffset

                            Repeater {
                                model: Math.max(27, hand.handCards.length)
                                CardFace {
                                    required property int index
                                    objectName: "displayHandCard-" + index
                                    visible: index < hand.handCards.length
                                    x: visible && index < hand.fanMetrics.xs.length ? hand.fanMetrics.xs[index] : 0
                                    y: visible && highlighted ? 0 : hand.liftOffset
                                    z: index
                                    Behavior on y { NumberAnimation { duration: 120; easing.type: Easing.OutQuad } }
                                    overlapped: true
                                    suppressLiftTransform: true
                                    exposedWidth: visible && index < hand.fanMetrics.exposed.length ? hand.fanMetrics.exposed[index] : hand.cardWidth
                                    cardData: visible
                                        ? hand.handCards[index]
                                        : ({rank: "", suit: "", red: false, wild: false, joker: false, label: "", code: -1})
                                    highlighted: visible && page.isCardHighlighted(cardData)
                                    displayWidth: hand.cardWidth
                                    displayHeight: hand.cardHeight
                                }
                            }
                        }
                    }
                }
            }
        }

        RowLayout {
            visible: viewModel.demoMode
            Layout.fillWidth: true
            Text {
                text: "示例数据 · 未连接游戏 · 未调用模型"
                color: Theme.faint
                font.family: Theme.family
                font.pixelSize: 12
                Layout.fillWidth: true
                elide: Text.ElideRight
            }
            ActionButton { objectName: "exitDemoButton"; visible: viewModel.demoMode; text: "退出演示"; subtle: true; font.pixelSize: 12; implicitHeight: 28; onClicked: viewModel.exit_demo() }
        }
    }
}
