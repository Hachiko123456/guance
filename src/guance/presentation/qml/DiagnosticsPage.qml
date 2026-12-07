import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic
import QtQuick.Dialogs as Dialogs

ScrollView {
    id: page
    objectName: "diagnosticsPage"
    clip: true
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
    property string actionFeedback: ""
    readonly property var summary: viewModel.handCaseSummary || ({})
    readonly property var batch: viewModel.handBatchResult || ({})
    readonly property var eventLogs: (viewModel && viewModel.logs) ? viewModel.logs : []

    component BodyText: Text {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
        font.family: Theme.family
        font.pixelSize: 12
        color: Theme.ink
    }

    function syncPicker() {
        const selected = handCasePicker.indexOfValue(viewModel.handCaseId)
        if (handCasePicker.currentIndex !== selected)
            handCasePicker.currentIndex = selected
    }

    Connections {
        target: viewModel
        function onHandCaseSelectionChanged() { Qt.callLater(page.syncPicker) }
    }

    Dialogs.FileDialog {
        id: importCaseDialog
        objectName: "importHandCaseDialog"
        title: "导入手牌核对案例"
        fileMode: Dialogs.FileDialog.OpenFile
        nameFilters: ["手牌核对案例 (*.zip)"]
        property url file
        onAccepted: {
            const chosen = selectedFile.toString() ? selectedFile : file
            viewModel.request_import_hand_case(chosen.toString())
        }
    }

    Timer {
        id: feedbackTimer
        interval: 4200
        repeat: false
        onTriggered: page.actionFeedback = ""
    }

    ColumnLayout {
        width: Math.max(0, page.availableWidth - 8)
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "诊断与复盘"; color: Theme.ink; font.family: Theme.family; font.pixelSize: 18; font.weight: Font.DemiBold }
                Text { text: "所有导出信息默认脱敏，不包含对手暗牌或凭证。"; color: Theme.muted; font.family: Theme.family; font.pixelSize: 11; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            }
            Badge { text: viewModel.lastError ? "需要处理" : "运行正常"; tone: viewModel.lastError ? "danger" : "success" }
        }

        // SYSTEM HEALTH SUMMARY CARD
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: diagnosticContent.implicitHeight + 24
            radius: Theme.radiusLg
            color: viewModel.lastError ? Theme.dangerSoft : Theme.panel
            border.color: viewModel.lastError ? Theme.danger : Theme.line

            ColumnLayout {
                id: diagnosticContent
                anchors.fill: parent
                anchors.margins: 12
                spacing: 8

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 10
                    Rectangle {
                        implicitWidth: 30; implicitHeight: 30; radius: 15
                        color: viewModel.lastError ? Theme.danger : Theme.accent
                        Text { anchors.centerIn: parent; text: viewModel.lastError ? "!" : "✓"; color: Theme.accentText; font.bold: true; font.pixelSize: 14 }
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 1
                        Text {
                            text: viewModel.lastError ? "同步异常" : "系统健康概览"
                            color: viewModel.lastError ? Theme.danger : Theme.ink
                            font.family: Theme.family
                            font.pixelSize: 14
                            font.weight: Font.DemiBold
                        }
                        Text {
                            text: viewModel.statusTitle + " · " + viewModel.networkMode
                            textFormat: Text.PlainText
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: 11
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                        }
                    }
                }

                // Quick health indicator badges
                Flow {
                    Layout.fillWidth: true
                    spacing: 6
                    Badge {
                        text: "模型 " + ((viewModel.modelState === "ready" || viewModel.modelState === "loaded") ? "就绪" : viewModel.modelState)
                        tone: (viewModel.modelState === "ready" || viewModel.modelState === "loaded") ? "success" : "warning"
                    }
                    Badge {
                        readonly property bool trusted: ["trusted", "ready", "installed", "already_trusted"].indexOf(String(viewModel.certificateState || "").toLowerCase()) >= 0
                        text: trusted ? "证书已受信任" : "证书未授权"
                        tone: trusted ? "success" : "neutral"
                    }
                    Badge {
                        text: viewModel.running ? "采集中" : "采集待机"
                        tone: viewModel.running ? "success" : "neutral"
                    }
                }

                SelectableText {
                    objectName: "diagnosticsErrorText"
                    text: viewModel.lastError || "当前无待处理错误；异常发生时会自动将脱敏摘要记录于此。"
                    color: viewModel.lastError ? Theme.danger : Theme.muted
                    font.family: Theme.family
                    font.pixelSize: 12
                    Layout.fillWidth: true
                    maxVisibleHeight: 120
                }

                RowLayout {
                    objectName: "diagnosticsActionRow"
                    Layout.fillWidth: true
                    spacing: 6
                    Item { Layout.fillWidth: true }
                    ActionButton {
                        objectName: "exportDiagnosticsButton"
                        text: "导出诊断包"
                        subtle: false
                        implicitHeight: 30
                        font.pixelSize: 12
                        onClicked: {
                            viewModel.request_export_diagnostics()
                            page.actionFeedback = "已提交导出请求，请稍候检查导出目录。"
                            feedbackTimer.restart()
                        }
                    }
                    ToolButton {
                        id: diagnosticsMoreButton
                        objectName: "diagnosticsMoreButton"
                        text: "⋯"
                        implicitWidth: 34
                        implicitHeight: 30
                        font.pixelSize: 17
                        Accessible.name: "更多诊断操作"
                        contentItem: Text { text: parent.text; font: parent.font; color: Theme.ink; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                        background: Rectangle { radius: Theme.radiusMd; color: parent.hovered ? Theme.surfaceHover : Theme.inset; border.color: Theme.line }
                        ToolTip.visible: hovered
                        ToolTip.text: "打开目录或清除提示"
                        onClicked: diagnosticsMenu.open()
                    }
                    Menu {
                        id: diagnosticsMenu
                        MenuItem {
                            objectName: "openDiagnosticsDirectoryButton"
                            text: "打开导出目录"
                            onTriggered: {
                                viewModel.request_open_diagnostics_directory()
                                page.actionFeedback = "已请求打开导出目录。"
                                feedbackTimer.restart()
                            }
                        }
                        MenuItem {
                            objectName: "openCaptureDirectoryButton"
                            text: "打开报文目录"
                            onTriggered: {
                                viewModel.request_open_capture_directory()
                                page.actionFeedback = "已请求打开当前报文目录。"
                                feedbackTimer.restart()
                            }
                        }
                        MenuItem {
                            objectName: "openAutoplayIncidentsButton"
                            text: "打开事故截图目录"
                            onTriggered: {
                                if (viewModel && typeof viewModel.request_open_autoplay_incidents === "function")
                                    viewModel.request_open_autoplay_incidents()
                                page.actionFeedback = "已请求打开自动出牌事故截图目录。"
                                feedbackTimer.restart()
                            }
                        }
                        MenuSeparator {}
                        MenuItem {
                            objectName: "clearErrorButton"
                            visible: viewModel.lastError !== ""
                            text: "清除提示"
                            onTriggered: {
                                viewModel.clear_last_error()
                                page.actionFeedback = "提示已清除。"
                                feedbackTimer.restart()
                            }
                        }
                    }
                }

                Text {
                    objectName: "diagnosticsActionFeedback"
                    visible: page.actionFeedback !== ""
                    text: page.actionFeedback
                    textFormat: Text.PlainText
                    color: Theme.accent
                    font.family: Theme.family
                    font.pixelSize: 11
                    horizontalAlignment: Text.AlignRight
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                }
            }
        }

        // HAND REVIEW CASES & BATCH RECOMPUTE CARD
        SectionCard {
            title: "手牌核对与离线复算"
            subtitle: "标记异常回合、导入导出案例 ZIP 并用当前模型批量对比复算"
            contentPadding: 12

            ColumnLayout {
                objectName: "handCasesPanel"
                Layout.fillWidth: true
                spacing: 8

                ComboBox {
                    id: handCasePicker
                    objectName: "handCasePicker"
                    Accessible.name: "选择手牌核对案例"
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    implicitHeight: 32
                    model: viewModel.handCases
                    textRole: "label"
                    valueRole: "id"
                    palette.button: Theme.inset
                    palette.buttonText: Theme.ink
                    palette.window: Theme.panelElevated
                    palette.text: Theme.ink
                    enabled: count > 0
                    displayText: currentIndex >= 0 ? currentText : (count ? "选择案例" : "暂无手牌案例")
                    contentItem: Text {
                        text: handCasePicker.displayText
                        textFormat: Text.PlainText
                        color: handCasePicker.enabled ? Theme.ink : Theme.faint
                        font.family: Theme.family
                        font.pixelSize: 12
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: 8
                        elide: Text.ElideRight
                    }
                    background: Rectangle {
                        radius: Theme.radiusMd
                        color: Theme.inset
                        border.color: Theme.line
                    }
                    delegate: ItemDelegate {
                        required property int index
                        required property var modelData
                        width: handCasePicker.width
                        highlighted: index === handCasePicker.highlightedIndex
                        contentItem: BodyText { text: modelData.label; verticalAlignment: Text.AlignVCenter }
                        background: Rectangle { color: parent.highlighted ? Theme.surfaceHover : Theme.panelElevated }
                    }
                    onActivated: {
                        if (currentIndex >= 0 && currentValue !== viewModel.handCaseId)
                            viewModel.request_hand_case_summary(currentValue)
                    }
                    onModelChanged: Qt.callLater(page.syncPicker)
                    Component.onCompleted: Qt.callLater(page.syncPicker)
                }

                Flow {
                    Layout.fillWidth: true
                    spacing: 6
                    ActionButton {
                        objectName: "markCurrentHandCase"
                        text: "标记回合"
                        implicitHeight: 28
                        font.pixelSize: 12
                        onClicked: viewModel.request_mark_hand_case()
                    }
                    ActionButton {
                        objectName: "importHandCaseButton"
                        text: "导入 ZIP"
                        subtle: true
                        implicitHeight: 28
                        font.pixelSize: 12
                        onClicked: importCaseDialog.open()
                    }
                    ActionButton {
                        objectName: "exportSelectedHandCase"
                        text: "导出此例 ZIP"
                        subtle: true
                        implicitHeight: 28
                        font.pixelSize: 12
                        enabled: handCasePicker.currentIndex >= 0 && handCasePicker.currentValue === viewModel.handCaseId
                        onClicked: viewModel.request_export_hand_case(handCasePicker.currentValue)
                    }
                }

                BodyText {
                    objectName: "handCaseFeedback"
                    text: viewModel.handCaseFeedback || ""
                    visible: text.length > 0
                    color: Theme.accent
                }

                Rectangle {
                    objectName: "handCaseSummary"
                    Layout.fillWidth: true
                    visible: handCasePicker.currentIndex >= 0 && handCasePicker.currentValue === viewModel.handCaseId
                             && !!page.summary.headline
                    implicitHeight: summaryCol.implicitHeight + 16
                    radius: Theme.radiusMd
                    color: Theme.inset
                    border.color: Theme.lineSubtle
                    ColumnLayout {
                        id: summaryCol
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 4
                        BodyText {
                            objectName: "handCaseHeadline"
                            text: page.summary.headline || ""
                            font.bold: true
                            font.pixelSize: 13
                        }
                        Repeater {
                            model: ["recommendation", "selection", "finding", "basis"]
                            BodyText {
                                required property string modelData
                                objectName: "handCase_" + modelData
                                text: page.summary[modelData] || ""
                                color: modelData === "basis" ? Theme.muted : Theme.ink
                                visible: text.length > 0
                            }
                        }
                    }
                }
            }

            Rectangle { Layout.fillWidth: true; height: 1; color: Theme.lineSubtle }

            ColumnLayout {
                objectName: "handBatchPanel"
                Layout.fillWidth: true
                spacing: 8
                RowLayout {
                    Layout.fillWidth: true
                    BodyText { text: "批量复算"; font.pixelSize: 13; font.bold: true }
                    ActionButton {
                        objectName: "recomputeHandCasesButton"
                        text: "复算全部案例"
                        implicitHeight: 28
                        font.pixelSize: 12
                        visible: !viewModel.handBatchBusy
                        enabled: handCasePicker.count > 0
                        onClicked: viewModel.request_recompute_hand_cases()
                    }
                    ActionButton {
                        objectName: "cancelHandBatchButton"
                        text: "停止复算"
                        danger: true
                        implicitHeight: 28
                        font.pixelSize: 12
                        visible: viewModel.handBatchBusy
                        onClicked: viewModel.request_cancel_hand_batch()
                    }
                }
                ProgressBar {
                    objectName: "handBatchProgress"
                    Layout.fillWidth: true
                    visible: viewModel.handBatchBusy
                    indeterminate: visible
                }
                BodyText {
                    objectName: "handBatchMessage"
                    text: page.batch.message || (viewModel.handBatchBusy ? "正在复算…" : "")
                    visible: text.length > 0
                    color: Theme.muted
                }
                Repeater {
                    model: page.batch.rows || []
                    Rectangle {
                        required property var modelData
                        required property int index
                        objectName: "handBatchCaseRow"
                        Layout.fillWidth: true
                        implicitHeight: batchRowCol.implicitHeight + 14
                        radius: Theme.radiusMd
                        color: Theme.inset
                        border.color: Theme.lineSubtle
                        ColumnLayout {
                            id: batchRowCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 4
                            BodyText {
                                objectName: "handBatchOutcome"
                                text: "案例 " + (Number.isInteger(modelData.index) && modelData.index > 0
                                              ? modelData.index : index + 1)
                                      + (modelData.label ? " · " + modelData.label : "")
                                font.bold: true
                            }
                            BodyText {
                                text: modelData.message || ""
                                visible: text.length > 0
                                color: Theme.muted
                            }
                            GridLayout {
                                Layout.fillWidth: true
                                columns: 2
                                columnSpacing: 10
                                rowSpacing: 4
                                BodyText { text: "原始候选"; color: Theme.faint; Layout.fillWidth: false; Layout.alignment: Qt.AlignTop }
                                BodyText { objectName: "handBatchOriginal"; text: modelData.original || "缺少记录" }
                                BodyText { text: "复算候选"; color: Theme.faint; Layout.fillWidth: false; Layout.alignment: Qt.AlignTop }
                                BodyText { objectName: "handBatchRecomputed"; text: modelData.recomputed || "暂无结果"; color: Theme.accent }
                            }
                        }
                    }
                }
            }
        }

        // COLLAPSIBLE LIVE EVENT LOGS (unlocking viewModel.logs)
        SectionCard {
            objectName: "liveLogsCard"
            visible: page.eventLogs.length > 0
            title: "实时运行日志"
            subtitle: "最近 " + page.eventLogs.length + " 条脱敏事件"
            collapsible: true
            expanded: false
            contentPadding: 12

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Repeater {
                    model: page.eventLogs.slice(-20).reverse()
                    Rectangle {
                        required property var modelData
                        Layout.fillWidth: true
                        implicitHeight: logRow.implicitHeight + 8
                        radius: Theme.radiusSm
                        color: Theme.inset
                        RowLayout {
                            id: logRow
                            anchors.fill: parent
                            anchors.margins: 4
                            spacing: 6
                            Text {
                                text: modelData.time || ""
                                color: Theme.faint
                                font.family: Theme.family
                                font.pixelSize: 10
                                Layout.preferredWidth: 52
                            }
                            Text {
                                text: modelData.level || "INFO"
                                color: modelData.level === "ERROR" ? Theme.danger
                                     : modelData.level === "WARNING" ? Theme.amber
                                     : Theme.accent
                                font.family: Theme.family
                                font.pixelSize: 10
                                font.bold: true
                                Layout.preferredWidth: 44
                            }
                            Text {
                                Layout.fillWidth: true
                                text: (modelData.code ? "[" + modelData.code + "] " : "") + (modelData.message || "")
                                color: Theme.muted
                                font.family: Theme.family
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                            }
                        }
                    }
                }
            }
        }

        // RUNTIME DETAILS LIST
        ColumnLayout {
            objectName: "diagnosticsList"
            visible: (viewModel.diagnostics || []).length > 0
            Layout.fillWidth: true
            spacing: 6
            Text { text: "运行详情"; color: Theme.muted; font.family: Theme.family; font.pixelSize: 12; font.weight: Font.DemiBold }
            Repeater {
                model: viewModel.diagnostics
                Rectangle {
                    objectName: "diagnosticEntry"
                    required property var modelData
                    Layout.fillWidth: true
                    implicitHeight: detailRow.implicitHeight + 16
                    radius: Theme.radiusMd
                    color: Theme.panel
                    border.color: Theme.lineSubtle
                    RowLayout {
                        id: detailRow
                        anchors.fill: parent
                        anchors.leftMargin: 12
                        anchors.rightMargin: 12
                        anchors.topMargin: 8
                        anchors.bottomMargin: 8
                        spacing: 12
                        Text {
                            text: modelData.label
                            textFormat: Text.PlainText
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: 12
                            font.weight: Font.Medium
                            Layout.minimumWidth: 92
                            Layout.preferredWidth: Math.max(108, Math.min(200, page.availableWidth * 0.30))
                            elide: Text.ElideRight
                        }
                        SelectableText {
                            objectName: "diagnosticValueText"
                            text: modelData.value
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: 11
                            Layout.fillWidth: true
                            maxVisibleHeight: 110
                        }
                    }
                }
            }
        }
        Item { Layout.fillHeight: true; implicitHeight: 8 }
    }
}
