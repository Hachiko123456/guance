import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs

ScrollView {
    id: page
    objectName: "settingsPage"
    clip: true
    contentWidth: availableWidth

    property bool modelDetailsExpanded: false
    readonly property var transferData: (viewModel && viewModel.dataTransfer) ? viewModel.dataTransfer : ({})
    readonly property var peerSyncData: (viewModel && viewModel.peerSync) ? viewModel.peerSync : ({})
    readonly property var modelHubData: (viewModel && viewModel.modelHub) ? viewModel.modelHub : ({})
    readonly property bool transferBusy: (viewModel && viewModel.dataTransferBusy !== undefined) ? !!viewModel.dataTransferBusy : false
    readonly property string transferFeedback: (viewModel && viewModel.dataTransferFeedback !== undefined) ? String(viewModel.dataTransferFeedback || "") : ""
    readonly property string transferTone: String((transferData && transferData.feedback_tone) ? transferData.feedback_tone : "neutral")
    readonly property string syncedDeviceName: String((transferData && transferData.device_name) ? transferData.device_name : "")
    onSyncedDeviceNameChanged: {
        if (deviceNameInput && !deviceNameInput.activeFocus)
            deviceNameInput.text = syncedDeviceName
    }

    Dialogs.FileDialog {
        id: modelDialog
        objectName: "modelFileDialog"
        title: "选择模型包或 legacy 模型"
        fileMode: Dialogs.FileDialog.OpenFile
        nameFilters: ["模型清单 (manifest.json)", "legacy NumPy 模型 (*.npz)", "模型文件 (*)"]
        property url file
        onAccepted: {
            const chosen = selectedFile.toString() ? selectedFile : file
            if (viewModel) viewModel.request_model_import(chosen)
        }
    }

    Dialogs.FileDialog {
        id: importDataDialog
        objectName: "importDataDialog"
        title: "选择一个或多个掼策数据包 (.zip)"
        fileMode: Dialogs.FileDialog.OpenFiles
        nameFilters: ["掼策数据包 (*.zip)", "所有文件 (*)"]
        property var files: []
        onAccepted: {
            var chosen = (selectedFiles && selectedFiles.length > 0) ? selectedFiles : files
            if (viewModel && typeof viewModel.request_data_import === "function" && chosen && chosen.length > 0) {
                viewModel.request_data_import(chosen)
            }
        }
    }

    Popup {
        id: removeDialog
        objectName: "removeCertificateDialog"
        modal: true
        width: Math.min(460, page.width - 40)
        anchors.centerIn: Overlay.overlay
        padding: 22
        closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside
        background: Rectangle { color: Theme.panelElevated; radius: Theme.radiusLg; border.color: Theme.line }
        contentItem: ColumnLayout {
            spacing: 14
            Text {
                Layout.fillWidth: true
                text: "确定移除掼策的本机网络授权吗？"
                color: Theme.ink
                font.family: Theme.family
                font.pixelSize: 16
                font.weight: Font.DemiBold
            }
            Text {
                Layout.fillWidth: true
                text: "移除后，掼策将停止使用本机采集组件，并恢复它接管前的网络设置。下次使用时需要重新授权。"
                color: Theme.muted
                font.family: Theme.family
                font.pixelSize: 12
                wrapMode: Text.WordWrap
                lineHeight: 1.4
            }
            RowLayout {
                Layout.fillWidth: true
                Item { Layout.fillWidth: true }
                ActionButton { objectName: "cancelRemoveButton"; text: "取消"; subtle: true; onClicked: removeDialog.close() }
                ActionButton {
                    objectName: "confirmRemoveButton"
                    text: "确认移除"
                    danger: true
                    onClicked: {
                        if (viewModel) viewModel.request_remove_certificate(true)
                        removeDialog.close()
                    }
                }
            }
        }
    }

    function modelMetadataValue(key, fallback) {
        var metadata = viewModel ? viewModel.modelMetadata : null
        if (!metadata || metadata[key] === undefined || metadata[key] === "")
            return fallback
        return String(metadata[key])
    }

    function modelBooleanLabel(key, trueLabel, falseLabel) {
        var metadata = (viewModel && viewModel.modelMetadata) ? viewModel.modelMetadata : {}
        if (metadata[key] === true) return trueLabel
        if (metadata[key] === false) return falseLabel
        return "未声明"
    }

    function modelCapabilitiesText() {
        var metadata = (viewModel && viewModel.modelMetadata) ? viewModel.modelMetadata : {}
        var capabilities = metadata.capabilities || {}
        var enabled = []
        for (var key in capabilities) {
            if (capabilities[key]) enabled.push(key)
        }
        return enabled.length ? enabled.join("、") : "未声明"
    }

    function catalogProblemsText() {
        var problems = (viewModel && viewModel.catalogProblems) ? viewModel.catalogProblems : []
        var parts = []
        for (var index = 0; index < problems.length && index < 3; index++) {
            var problem = problems[index]
            parts.push((problem.directory !== "" ? problem.directory : "目录") + "：" + problem.code)
        }
        return parts.join("；")
    }

    function modelStateBadgeText() {
        var st = viewModel ? String(viewModel.modelState || "") : ""
        if (st === "ready" || st === "loaded") return "已就绪"
        if (st === "loading") return "切换中"
        if (st === "error") return "异常"
        if (st === "unavailable") return "未就绪"
        return "待加载"
    }

    function modelStateTone() {
        var st = viewModel ? String(viewModel.modelState || "") : ""
        if (st === "ready" || st === "loaded") return "success"
        if (st === "loading") return "warning"
        if (st === "error" || st === "unavailable") return "danger"
        return "warning"
    }

    function syncModelSelector() {
        if (!modelSelectorCombo || !viewModel)
            return
        var opts = viewModel.catalogOptions || []
        var target = String(viewModel.activeModelId || "")
        var found = -1
        for (var i = 0; i < opts.length; i++) {
            if (String(opts[i].model_id || "") === target) {
                found = i
                break
            }
        }
        if (modelSelectorCombo.currentIndex !== found)
            modelSelectorCombo.currentIndex = found
    }

    Connections {
        target: viewModel
        function onCatalogChanged() {
            Qt.callLater(page.syncModelSelector)
        }
    }

    ColumnLayout {
        width: Math.max(0, page.availableWidth - 6)
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Text { text: "设置"; color: Theme.ink; font.family: Theme.family; font.pixelSize: 18; font.weight: Font.DemiBold }
            Text { text: "模型切换、续局、主题与网络配置"; color: Theme.muted; font.family: Theme.family; font.pixelSize: 12; Layout.fillWidth: true; elide: Text.ElideRight }
        }

        // MODEL CENTER CARD
        Rectangle {
            id: modelCard
            Layout.fillWidth: true
            implicitHeight: modelCardContent.implicitHeight + 22
            radius: Theme.radiusLg
            color: Theme.panel
            border.color: Theme.line

            ColumnLayout {
                id: modelCardContent
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 11
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    Text {
                        text: "模型中心"
                        color: Theme.ink
                        font.family: Theme.family
                        font.pixelSize: 15
                        font.weight: Font.DemiBold
                    }
                    Badge {
                        text: page.modelStateBadgeText()
                        tone: page.modelStateTone()
                    }
                    Item { Layout.fillWidth: true }
                    ActionButton {
                        objectName: "catalogRefreshButton"
                        text: "刷新"
                        subtle: true
                        implicitHeight: 28
                        horizontalPadding: 9
                        font.pixelSize: 12
                        enabled: viewModel ? (!viewModel.demoMode && !viewModel.busy) : false
                        onClicked: if (viewModel) viewModel.request_catalog_refresh()
                    }
                    ActionButton {
                        objectName: "openCatalogDirButton"
                        text: "目录"
                        subtle: true
                        implicitHeight: 28
                        horizontalPadding: 9
                        font.pixelSize: 12
                        enabled: viewModel ? !viewModel.demoMode : false
                        onClicked: if (viewModel) viewModel.request_open_catalog_directory()
                    }
                    ActionButton {
                        objectName: "importModelButton"
                        text: "导入"
                        subtle: true
                        implicitHeight: 28
                        horizontalPadding: 9
                        font.pixelSize: 12
                        enabled: viewModel ? (!viewModel.demoMode && !viewModel.running && !viewModel.busy) : false
                        onClicked: modelDialog.open()
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    ComboBox {
                        id: modelSelectorCombo
                        objectName: "modelSelectorCombo"
                        Accessible.name: "选择本地目录模型"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        implicitHeight: 34
                        model: viewModel ? viewModel.catalogOptions : []
                        textRole: "label"
                        valueRole: "model_id"
                        palette.button: Theme.inset
                        palette.buttonText: Theme.ink
                        palette.window: Theme.panelElevated
                        palette.text: Theme.ink
                        enabled: viewModel ? (!viewModel.demoMode && !viewModel.running && !viewModel.busy && count > 0) : false
                        displayText: currentIndex >= 0 ? currentText : (count > 0 ? "请选择模型" : "目录内暂无可用模型")
                        contentItem: Text {
                            text: modelSelectorCombo.displayText
                            textFormat: Text.PlainText
                            color: modelSelectorCombo.enabled ? Theme.ink : Theme.muted
                            font.family: Theme.family
                            font.pixelSize: 12
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 10
                            rightPadding: 6
                            elide: Text.ElideRight
                        }
                        background: Rectangle {
                            radius: Theme.radiusMd
                            color: Theme.inset
                            border.color: modelSelectorCombo.activeFocus ? Theme.accent : Theme.line
                        }
                        delegate: ItemDelegate {
                            required property int index
                            required property var modelData
                            width: modelSelectorCombo.width
                            highlighted: index === modelSelectorCombo.highlightedIndex
                            contentItem: Text {
                                text: modelData.label || modelData.model_id || ""
                                textFormat: Text.PlainText
                                color: Theme.ink
                                font.family: Theme.family
                                font.pixelSize: 12
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                            }
                            background: Rectangle {
                                color: parent.highlighted ? Theme.surfaceHover : Theme.panelElevated
                            }
                        }
                        onActivated: function(index) {
                            if (!viewModel || index < 0) return
                            var opts = viewModel.catalogOptions || []
                            if (index >= opts.length) return
                            var chosenId = String(opts[index].model_id || "")
                            if (chosenId !== "" && chosenId !== String(viewModel.activeModelId || ""))
                                viewModel.request_catalog_model(chosenId)
                        }
                        onModelChanged: Qt.callLater(page.syncModelSelector)
                        Component.onCompleted: Qt.callLater(page.syncModelSelector)
                    }
                    ActionButton {
                        objectName: "useLatestModelButton"
                        text: "默认最新"
                        subtle: true
                        implicitHeight: 34
                        horizontalPadding: 10
                        font.pixelSize: 12
                        visible: viewModel ? (viewModel.latestCatalogModelId !== "" && viewModel.activeModelId !== viewModel.latestCatalogModelId) : false
                        enabled: viewModel ? (!viewModel.demoMode && !viewModel.running && !viewModel.busy) : false
                        onClicked: if (viewModel && viewModel.latestCatalogModelId !== "") viewModel.request_catalog_model(viewModel.latestCatalogModelId)
                    }
                }

                Text {
                    objectName: "modelSwitchLockedHint"
                    visible: viewModel ? (viewModel.running || viewModel.busy) : false
                    text: "对局或采集运行中，请先停止后再切换模型。"
                    color: Theme.amber
                    font.family: Theme.family
                    font.pixelSize: 11
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    Text {
                        objectName: "activeModelField"
                        text: "当前选择：" + ((viewModel && viewModel.activeModelSummary !== "") ? viewModel.activeModelSummary : "未选择（推荐保持不可用）")
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: 12
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                    }
                    ActionButton {
                        objectName: "modelDetailsToggleButton"
                        text: page.modelDetailsExpanded ? "收起参数" : "展开参数"
                        subtle: true
                        implicitHeight: 26
                        horizontalPadding: 8
                        font.pixelSize: 11
                        onClicked: page.modelDetailsExpanded = !page.modelDetailsExpanded
                    }
                }

                Text {
                    objectName: "catalogDirectoryField"
                    visible: viewModel ? (viewModel.catalogDirectory !== "") : false
                    text: "统一目录：" + (viewModel ? viewModel.catalogDirectory : "") + "（默认最新）"
                    color: Theme.faint
                    font.family: Theme.family
                    font.pixelSize: 11
                    Layout.fillWidth: true
                    elide: Text.ElideMiddle
                }

                Rectangle {
                    id: modelHubSyncBar
                    objectName: "modelHubSyncBar"
                    visible: !!(page.modelHubData && page.modelHubData.configured)
                    Layout.fillWidth: true
                    implicitHeight: modelHubCol.implicitHeight + 12
                    radius: Theme.radiusSm
                    color: Theme.inset
                    border.color: Theme.lineSubtle
                    readonly property string hubState: String((page.modelHubData && page.modelHubData.state) ? page.modelHubData.state : "")
                    readonly property bool hubBusy: hubState === "checking" || hubState === "downloading" || hubState === "verifying"
                    readonly property string hubTone: String((page.modelHubData && page.modelHubData.tone) ? page.modelHubData.tone : "neutral")

                    ColumnLayout {
                        id: modelHubCol
                        anchors.fill: parent
                        anchors.margins: 6
                        spacing: 4

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                objectName: "modelHubStatusText"
                                Layout.fillWidth: true
                                text: "云端同步：" + String((page.modelHubData && page.modelHubData.status_text) ? page.modelHubData.status_text : "")
                                color: modelHubSyncBar.hubTone === "success" ? Theme.accent
                                     : (modelHubSyncBar.hubTone === "warning" ? Theme.amber
                                     : (modelHubSyncBar.hubTone === "danger" ? Theme.danger : Theme.muted))
                                font.family: Theme.family
                                font.pixelSize: 11
                                elide: Text.ElideRight
                                textFormat: Text.PlainText
                            }
                            ActionButton {
                                objectName: "modelHubCheckButton"
                                text: modelHubSyncBar.hubBusy ? "同步中" : "检查更新"
                                subtle: true
                                implicitHeight: 24
                                horizontalPadding: 8
                                font.pixelSize: 11
                                enabled: !!(viewModel && !viewModel.demoMode && page.modelHubData && page.modelHubData.enabled && !modelHubSyncBar.hubBusy)
                                onClicked: if (viewModel && typeof viewModel.request_model_hub_sync === "function") viewModel.request_model_hub_sync()
                            }
                        }

                        Rectangle {
                            objectName: "modelHubProgressBar"
                            visible: modelHubSyncBar.hubState === "downloading" || modelHubSyncBar.hubState === "verifying"
                            Layout.fillWidth: true
                            height: 4
                            radius: 2
                            color: Theme.lineSubtle
                            Rectangle {
                                anchors.left: parent.left
                                anchors.top: parent.top
                                anchors.bottom: parent.bottom
                                radius: 2
                                color: Theme.accent
                                width: Math.max(4, Math.round(parent.width * Math.max(0, Math.min(1, Number((page.modelHubData && page.modelHubData.progress) ? page.modelHubData.progress : 0)))))
                            }
                        }
                    }
                }

                Text {
                    objectName: "catalogEmptyField"
                    visible: viewModel ? (viewModel.catalogEntries.length === 0) : true
                    text: "未发现模型包：把完整模型包复制到本机统一模型目录后点击「刷新」。"
                    color: Theme.faint
                    font.family: Theme.family
                    font.pixelSize: 11
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                }

                ListView {
                    objectName: "catalogList"
                    Layout.fillWidth: true
                    Layout.preferredHeight: (viewModel && viewModel.catalogEntries.length > 0)
                        ? Math.min(118, Math.max(40, viewModel.catalogEntries.length * 42))
                        : 0
                    clip: true
                    spacing: 4
                    visible: viewModel ? (viewModel.catalogEntries.length > 0) : false
                    model: viewModel ? viewModel.catalogEntries : []
                    delegate: Rectangle {
                        width: ListView.view ? ListView.view.width : 0
                        height: 38
                        radius: Theme.radiusSm
                        readonly property bool isSelected: viewModel && viewModel.activeModelId === modelData.model_id
                        color: isSelected ? Theme.accentSoft : Theme.inset
                        border.color: isSelected ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.45) : Theme.lineSubtle
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 8
                            anchors.rightMargin: 6
                            spacing: 6
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 0
                                Text {
                                    text: modelData.model_id
                                          + (viewModel && viewModel.latestCatalogModelId === modelData.model_id ? " · 最新" : "")
                                          + (modelData.directory && modelData.directory !== modelData.model_id ? " [" + modelData.directory + "]" : "")
                                    color: isSelected ? Theme.accent : Theme.ink
                                    font.family: Theme.family
                                    font.pixelSize: 12
                                    font.weight: isSelected ? Font.DemiBold : Font.Normal
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                                Text {
                                    text: modelData.provider + " / " + modelData.classification
                                          + (modelData.experimental ? " · 实验性" : "")
                                          + (modelData.fingerprint !== "" ? " · " + modelData.fingerprint : "")
                                    color: Theme.faint
                                    font.family: Theme.family
                                    font.pixelSize: 10
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                            }
                            ActionButton {
                                objectName: "catalogSelectButton-" + modelData.model_id
                                text: isSelected ? "已选" : "选择"
                                subtle: !isSelected
                                primary: isSelected
                                implicitHeight: 26
                                horizontalPadding: 10
                                font.pixelSize: 11
                                enabled: viewModel ? (!viewModel.demoMode && !viewModel.running && !viewModel.busy) : false
                                onClicked: if (viewModel) viewModel.request_catalog_model(modelData.model_id)
                            }
                        }
                    }
                }

                Text {
                    objectName: "catalogProblemsField"
                    visible: viewModel ? (viewModel.catalogProblems.length > 0) : false
                    text: "发现 " + (viewModel ? viewModel.catalogProblems.length : 0) + " 个不可用条目：" + catalogProblemsText()
                    color: Theme.amber
                    font.family: Theme.family
                    font.pixelSize: 11
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                }

                ColumnLayout {
                    id: modelTechDetails
                    objectName: "modelTechDetails"
                    Layout.fillWidth: true
                    visible: page.modelDetailsExpanded
                    spacing: 4
                    Rectangle { Layout.fillWidth: true; height: 1; color: Theme.lineSubtle }
                    Text { text: viewModel ? viewModel.modelSummary : ""; color: Theme.muted; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelStatusField"; text: "状态：" + modelMetadataValue("status", viewModel ? viewModel.modelState : ""); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelProviderField"; text: "提供方：" + modelMetadataValue("provider", "未声明") + "    后端：" + modelMetadataValue("backend", "未声明"); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelRuntimeField"; text: "运行时：" + modelMetadataValue("runtime", "未声明") + " " + modelMetadataValue("runtime_version", "") + "    契约：" + modelMetadataValue("runtime_contract", "未声明") + "    版本：" + modelMetadataValue("model_version", "未声明") + "    迭代：" + modelMetadataValue("iteration", "未声明"); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelDeviceField"; visible: text.length > 0; text: modelMetadataValue("device_summary", ""); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelCapabilitiesField"; text: "能力：" + modelCapabilitiesText(); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelExperimentalField"; text: "类型：" + modelBooleanLabel("experimental", "实验性", "常规") + " / " + modelMetadataValue("classification", "未声明") + "    生产就绪：" + modelBooleanLabel("production_ready", "是", "否") + "    强度声明：" + modelBooleanLabel("strength_claim", "是", "否"); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelEvaluationField"; text: "正式评估：" + modelMetadataValue("formal_evaluation_status", "未声明") + "    Champion：" + modelMetadataValue("champion_status", "未声明"); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelScoreField"; text: "分数：" + (modelMetadataValue("score_kind", "未声明").indexOf("policy_path") >= 0 ? "策略/路径分数（非胜率）" : modelMetadataValue("score_kind", "未声明")); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelFingerprintField"; text: "模型指纹：" + modelMetadataValue("fingerprint", "未声明") + "    制品/包指纹：" + modelMetadataValue("bundle_fingerprint", "未声明"); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { objectName: "modelDeploymentFingerprintField"; text: "部署指纹：" + modelMetadataValue("deployment_fingerprint", "未声明"); color: Theme.faint; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight }
                }
            }
        }

        RematchSettings {
            Layout.fillWidth: true
            session: viewModel ? (viewModel.rematch || null) : null
            liveMode: viewModel ? (!viewModel.demoMode && !viewModel.busy) : false
        }

        // APPEARANCE & THEME CARD (unlocking Theme.qml + viewModel.set_theme)
        SectionCard {
            title: "外观与护眼主题"
            subtitle: "默认深色战术 HUD，实时切换并自动保存"
            contentPadding: 14

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Text {
                    text: "界面配色"
                    color: Theme.muted
                    font.family: Theme.family
                    font.pixelSize: 12
                    Layout.fillWidth: true
                }
                SegmentedControl {
                    objectName: "themeModeSelector"
                    compact: true
                    currentValue: viewModel ? viewModel.themeMode : "dark"
                    options: [
                        {value: "dark", label: "深色 HUD", objectName: "themeDarkOption"},
                        {value: "light", label: "清爽浅色", objectName: "themeLightOption"},
                        {value: "system", label: "跟随系统", objectName: "themeSystemOption"}
                    ]
                    onSelected: function(val) { if (viewModel) viewModel.set_theme(val) }
                }
            }
        }

        // DEBUG CAPTURE & NETWORK CARD
        SectionCard {
            title: "调试报文保存"
            subtitle: "仅用于本地离线调试，单次上限 256 MB，不进入普通诊断包"
            contentPadding: 14
            headerAccessory: Switch {
                id: debugCaptureSwitch
                objectName: "debugCaptureSwitch"
                checked: viewModel ? viewModel.debugCaptureEnabled : false
                enabled: viewModel ? (!viewModel.running && !viewModel.busy) : false
                onToggled: if (viewModel) viewModel.set_debug_capture_enabled(checked)
                indicator: Rectangle {
                    implicitWidth: 40
                    implicitHeight: 22
                    x: debugCaptureSwitch.leftPadding
                    y: parent.height / 2 - height / 2
                    radius: 11
                    color: debugCaptureSwitch.checked ? Theme.accent : Theme.inset
                    border.width: 1
                    border.color: debugCaptureSwitch.checked ? Theme.accent : Theme.line
                    Behavior on color { ColorAnimation { duration: 120 } }
                    Rectangle {
                        x: debugCaptureSwitch.checked ? parent.width - width - 3 : 3
                        anchors.verticalCenter: parent.verticalCenter
                        width: 16
                        height: 16
                        radius: 8
                        color: debugCaptureSwitch.checked ? Theme.accentText : Theme.muted
                        Behavior on x { NumberAnimation { duration: 120; easing.type: Easing.OutQuad } }
                    }
                }
            }
            Text {
                text: "保存白名单 WebSocket 报文到 local_data/debug/captures；下次开始使用时生效。"
                color: Theme.muted
                font.family: Theme.family
                font.pixelSize: 12
                wrapMode: Text.WordWrap
                Layout.fillWidth: true
            }
        }

        // MULTI-MACHINE DATASET EXPORT & IMPORT CARD
        SectionCard {
            objectName: "dataTransferCard"
            title: "对局数据导出与导入"
            subtitle: "含战绩、牌谱、抓包与模型元数据；不含证书、Cookie 或暗牌"
            contentPadding: 14
            headerAccessory: Badge {
                text: page.transferBusy
                      ? "处理中"
                      : ((page.transferData.short_id || "") !== "" ? ("ID " + page.transferData.short_id) : "本机")
                tone: page.transferBusy ? "warning" : "info"
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Text {
                    text: "本机名称"
                    color: Theme.muted
                    font.family: Theme.family
                    font.pixelSize: 12
                }
                TextField {
                    id: deviceNameInput
                    objectName: "deviceNameInput"
                    Layout.fillWidth: true
                    Layout.minimumWidth: 100
                    implicitHeight: 30
                    text: page.syncedDeviceName
                    placeholderText: "例如：书房台式机 / 笔记本"
                    maximumLength: 48
                    color: Theme.ink
                    placeholderTextColor: Theme.faint
                    font.family: Theme.family
                    font.pixelSize: 12
                    selectByMouse: true
                    enabled: viewModel ? (!viewModel.demoMode && !page.transferBusy && !!page.transferData.available) : false
                    leftPadding: 10
                    rightPadding: 10
                    background: Rectangle {
                        radius: Theme.radiusMd
                        color: Theme.inset
                        border.width: 1
                        border.color: deviceNameInput.activeFocus ? Theme.accent : Theme.line
                    }
                    onAccepted: {
                        var trimmed = text.trim()
                        if (trimmed !== "" && viewModel && typeof viewModel.request_rename_device === "function")
                            viewModel.request_rename_device(trimmed)
                    }
                }
                ActionButton {
                    objectName: "saveDeviceNameButton"
                    text: "保存"
                    subtle: true
                    implicitHeight: 30
                    horizontalPadding: 10
                    font.pixelSize: 12
                    enabled: viewModel
                             ? (!viewModel.demoMode && !page.transferBusy && !!page.transferData.available
                                && deviceNameInput.text.trim() !== ""
                                && deviceNameInput.text.trim() !== page.syncedDeviceName)
                             : false
                    onClicked: {
                        var trimmed = deviceNameInput.text.trim()
                        if (trimmed !== "" && viewModel && typeof viewModel.request_rename_device === "function")
                            viewModel.request_rename_device(trimmed)
                    }
                }
            }

            Text {
                objectName: "dataTransferCountsText"
                Layout.fillWidth: true
                text: "本机 " + Number(page.transferData.local_matches || 0) + " 局"
                      + "（牌谱 " + Number(page.transferData.local_replays || 0) + " 份"
                      + " · 抓包 " + Number(page.transferData.local_captures || 0) + " 组"
                      + " · 轨迹 " + Number(page.transferData.training_episodes || 0) + " 条）"
                      + (Number(page.transferData.imported_matches || 0) > 0
                         || Number(page.transferData.imported_captures || 0) > 0
                         || Number(page.transferData.imported_replays || 0) > 0
                         ? ("  ·  已导入 " + Number(page.transferData.imported_matches || 0) + " 局（"
                            + Number(page.transferData.remote_devices || 0) + " 台设备 · 牌谱 "
                            + Number(page.transferData.imported_replays || 0) + " 份 · 抓包 "
                            + Number(page.transferData.imported_captures || 0) + " 组）")
                         : "  ·  尚未导入其他设备数据")
                color: Theme.muted
                font.family: Theme.family
                font.pixelSize: 11
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
            }

            Flow {
                Layout.fillWidth: true
                spacing: 12
                CheckBox {
                    id: exportIncludeIncidentsCheck
                    objectName: "exportIncludeIncidentsCheck"
                    checked: false
                    enabled: viewModel ? (!viewModel.demoMode && !page.transferBusy && !!page.transferData.available) : false
                    padding: 0
                    spacing: 6
                    text: "含脱敏异常现场图（" + Number(page.transferData.local_incidents || 0) + " 张）"
                    font.family: Theme.family
                    font.pixelSize: 11
                    indicator: Rectangle {
                        implicitWidth: 15
                        implicitHeight: 15
                        y: parent.height / 2 - height / 2
                        radius: 4
                        color: exportIncludeIncidentsCheck.checked ? Theme.accent : Theme.inset
                        border.width: 1
                        border.color: exportIncludeIncidentsCheck.checked ? Theme.accent : Theme.line
                        Canvas {
                            anchors.fill: parent
                            visible: exportIncludeIncidentsCheck.checked
                            property color strokeColor: Theme.accentText
                            onStrokeColorChanged: requestPaint()
                            onVisibleChanged: if (visible) requestPaint()
                            onPaint: {
                                var ctx = getContext("2d")
                                ctx.reset()
                                ctx.strokeStyle = strokeColor
                                ctx.lineWidth = 2.0
                                ctx.lineCap = "round"
                                ctx.lineJoin = "round"
                                ctx.beginPath()
                                ctx.moveTo(3.5, 7.6)
                                ctx.lineTo(6.3, 10.4)
                                ctx.lineTo(11.5, 4.7)
                                ctx.stroke()
                            }
                        }
                    }
                    contentItem: Text {
                        text: exportIncludeIncidentsCheck.text
                        font: exportIncludeIncidentsCheck.font
                        color: exportIncludeIncidentsCheck.enabled ? Theme.muted : Theme.faint
                        leftPadding: exportIncludeIncidentsCheck.indicator.width + exportIncludeIncidentsCheck.spacing
                        verticalAlignment: Text.AlignVCenter
                        textFormat: Text.PlainText
                    }
                }
                CheckBox {
                    id: exportIncludeHandCasesCheck
                    objectName: "exportIncludeHandCasesCheck"
                    checked: false
                    enabled: viewModel ? (!viewModel.demoMode && !page.transferBusy && !!page.transferData.available) : false
                    padding: 0
                    spacing: 6
                    text: "含脱敏手牌案例（" + Number(page.transferData.local_hand_cases || 0) + " 份）"
                    font.family: Theme.family
                    font.pixelSize: 11
                    indicator: Rectangle {
                        implicitWidth: 15
                        implicitHeight: 15
                        y: parent.height / 2 - height / 2
                        radius: 4
                        color: exportIncludeHandCasesCheck.checked ? Theme.accent : Theme.inset
                        border.width: 1
                        border.color: exportIncludeHandCasesCheck.checked ? Theme.accent : Theme.line
                        Canvas {
                            anchors.fill: parent
                            visible: exportIncludeHandCasesCheck.checked
                            property color strokeColor: Theme.accentText
                            onStrokeColorChanged: requestPaint()
                            onVisibleChanged: if (visible) requestPaint()
                            onPaint: {
                                var ctx = getContext("2d")
                                ctx.reset()
                                ctx.strokeStyle = strokeColor
                                ctx.lineWidth = 2.0
                                ctx.lineCap = "round"
                                ctx.lineJoin = "round"
                                ctx.beginPath()
                                ctx.moveTo(3.5, 7.6)
                                ctx.lineTo(6.3, 10.4)
                                ctx.lineTo(11.5, 4.7)
                                ctx.stroke()
                            }
                        }
                    }
                    contentItem: Text {
                        text: exportIncludeHandCasesCheck.text
                        font: exportIncludeHandCasesCheck.font
                        color: exportIncludeHandCasesCheck.enabled ? Theme.muted : Theme.faint
                        leftPadding: exportIncludeHandCasesCheck.indicator.width + exportIncludeHandCasesCheck.spacing
                        verticalAlignment: Text.AlignVCenter
                        textFormat: Text.PlainText
                    }
                }
            }

            Flow {
                Layout.fillWidth: true
                spacing: 8
                ActionButton {
                    objectName: "exportDataIncrementalButton"
                    text: page.transferBusy ? "处理中…" : "一键增量导出"
                    primary: true
                    implicitHeight: 30
                    horizontalPadding: 12
                    font.pixelSize: 12
                    enabled: viewModel ? (!viewModel.demoMode && !page.transferBusy && !!page.transferData.available) : false
                    onClicked: {
                        if (viewModel && typeof viewModel.request_data_export_with_options === "function")
                            viewModel.request_data_export_with_options(true, exportIncludeIncidentsCheck.checked, exportIncludeHandCasesCheck.checked)
                        else if (viewModel && typeof viewModel.request_data_export === "function")
                            viewModel.request_data_export(true)
                    }
                }
                ActionButton {
                    objectName: "exportDataFullButton"
                    text: "全量导出"
                    subtle: true
                    implicitHeight: 30
                    horizontalPadding: 10
                    font.pixelSize: 12
                    enabled: viewModel ? (!viewModel.demoMode && !page.transferBusy && !!page.transferData.available) : false
                    onClicked: {
                        if (viewModel && typeof viewModel.request_data_export_with_options === "function")
                            viewModel.request_data_export_with_options(false, exportIncludeIncidentsCheck.checked, exportIncludeHandCasesCheck.checked)
                        else if (viewModel && typeof viewModel.request_data_export === "function")
                            viewModel.request_data_export(false)
                    }
                }
                ActionButton {
                    objectName: "importDataButton"
                    text: "一键导入合并"
                    implicitHeight: 30
                    horizontalPadding: 12
                    font.pixelSize: 12
                    enabled: viewModel ? (!viewModel.demoMode && !page.transferBusy && !!page.transferData.available) : false
                    onClicked: importDataDialog.open()
                }
                ActionButton {
                    objectName: "openExportsDirButton"
                    text: "导出目录"
                    subtle: true
                    implicitHeight: 30
                    horizontalPadding: 10
                    font.pixelSize: 12
                    onClicked: if (viewModel && typeof viewModel.request_open_exports_dir === "function") viewModel.request_open_exports_dir()
                }
            }

            Text {
                objectName: "dataTransferFeedbackText"
                visible: page.transferFeedback !== ""
                Layout.fillWidth: true
                text: page.transferFeedback
                color: page.transferTone === "success" ? Theme.accent
                     : (page.transferTone === "danger" ? Theme.danger
                        : (page.transferTone === "warning" ? Theme.amber
                           : (page.transferTone === "info" ? Theme.info : Theme.muted)))
                font.family: Theme.family
                font.pixelSize: 11
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
            }
        }

        SectionCard {
            id: peerSyncCardSection
            objectName: "peerSyncCard"
            visible: !!(page.peerSyncData && page.peerSyncData.configured)
            title: "双机加密通道（EMQX）"
            subtitle: "2 台默认同在 1 房免配；3 台及以上请按组切房"
            contentPadding: 14
            readonly property string activeRoomChoice: {
                var r = String((page.peerSyncData && page.peerSyncData.room_choice) ? page.peerSyncData.room_choice : "1").trim()
                return r !== "" ? r : "1"
            }
            readonly property string activeRoomLabel: {
                var lbl = String((page.peerSyncData && page.peerSyncData.room_label) ? page.peerSyncData.room_label : "").trim()
                if (lbl !== "") return lbl
                if (activeRoomChoice === "off") return "单机"
                return /^\d+$/.test(activeRoomChoice) ? (activeRoomChoice + "房") : activeRoomChoice.slice(0, 12)
            }
            function applyRoomChoice(code) {
                var clean = String(code || "").trim()
                if (clean === "") return
                if (viewModel && typeof viewModel.request_peer_sync_room === "function")
                    viewModel.request_peer_sync_room(clean)
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Rectangle {
                    width: 8
                    height: 8
                    radius: 4
                    color: {
                        var t = String((page.peerSyncData && page.peerSyncData.tone) ? page.peerSyncData.tone : "neutral")
                        if (t === "success") return Theme.accent
                        if (t === "warning") return Theme.amber
                        if (t === "danger") return Theme.danger
                        if (t === "info") return Theme.info
                        return Theme.faint
                    }
                }
                Text {
                    objectName: "peerSyncStatusText"
                    Layout.fillWidth: true
                    text: String((page.peerSyncData && page.peerSyncData.status_text) ? page.peerSyncData.status_text : "未连接")
                    color: Theme.ink
                    font.family: Theme.family
                    font.pixelSize: 12
                    elide: Text.ElideRight
                    textFormat: Text.PlainText
                }
                ActionButton {
                    objectName: "peerSyncPingButton"
                    text: "测延迟"
                    subtle: true
                    implicitHeight: 26
                    horizontalPadding: 10
                    font.pixelSize: 11
                    enabled: viewModel ? (!viewModel.demoMode && String(page.peerSyncData.state || "") === "connected") : false
                    onClicked: if (viewModel && typeof viewModel.request_peer_sync_ping === "function") viewModel.request_peer_sync_ping()
                }
            }

            Flow {
                Layout.fillWidth: true
                spacing: 6

                Repeater {
                    model: [
                        { code: "1", label: "1房（默认）" },
                        { code: "2", label: "2房" },
                        { code: "3", label: "3房" },
                        { code: "4", label: "4房" },
                        { code: "off", label: "单机关闭" }
                    ]
                    delegate: ActionButton {
                        required property var modelData
                        objectName: "peerSyncRoomBtn_" + modelData.code
                        text: modelData.label
                        primary: peerSyncCardSection.activeRoomChoice === modelData.code
                        subtle: false
                        implicitHeight: 26
                        horizontalPadding: 10
                        font.pixelSize: 11
                        enabled: viewModel ? !viewModel.demoMode : false
                        onClicked: peerSyncCardSection.applyRoomChoice(modelData.code)
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 8

                TextField {
                    id: peerSyncCustomRoomField
                    objectName: "peerSyncCustomRoomField"
                    Layout.fillWidth: true
                    implicitHeight: 30
                    placeholderText: "自定义组队房号（字母/数字，如 team2）"
                    placeholderTextColor: Theme.faint
                    color: Theme.ink
                    font.family: Theme.family
                    font.pixelSize: 12
                    leftPadding: 10
                    rightPadding: 10
                    enabled: viewModel ? !viewModel.demoMode : false
                    background: Rectangle {
                        radius: Theme.radiusMd
                        color: Theme.inset
                        border.width: 1
                        border.color: peerSyncCustomRoomField.activeFocus ? Theme.accent : Theme.line
                    }
                    onAccepted: {
                        var trimmed = text.trim()
                        if (trimmed !== "") peerSyncCardSection.applyRoomChoice(trimmed)
                    }
                }

                ActionButton {
                    objectName: "peerSyncCustomRoomApplyButton"
                    text: "切换房间"
                    subtle: true
                    implicitHeight: 30
                    horizontalPadding: 10
                    font.pixelSize: 12
                    enabled: viewModel ? (!viewModel.demoMode && peerSyncCustomRoomField.text.trim() !== "") : false
                    onClicked: peerSyncCardSection.applyRoomChoice(peerSyncCustomRoomField.text.trim())
                }
            }

            Text {
                objectName: "peerSyncRoomErrorText"
                visible: String((page.peerSyncData && page.peerSyncData.room_error) ? page.peerSyncData.room_error : "") !== ""
                Layout.fillWidth: true
                text: String((page.peerSyncData && page.peerSyncData.room_error) ? page.peerSyncData.room_error : "")
                color: Theme.danger
                font.family: Theme.family
                font.pixelSize: 11
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
            }

            Text {
                visible: String((page.peerSyncData && page.peerSyncData.room_id) ? page.peerSyncData.room_id : "") !== ""
                    || peerSyncCardSection.activeRoomChoice === "off"
                Layout.fillWidth: true
                text: peerSyncCardSection.activeRoomChoice === "off"
                    ? ("当前：单机模式 · 本机：" + String(page.peerSyncData.self_short_id || ""))
                    : ("房间：" + peerSyncCardSection.activeRoomLabel
                       + (String(page.peerSyncData.room_id || "") !== "" ? ("（" + String(page.peerSyncData.room_id || "") + "）") : "")
                       + " · 本机：" + String(page.peerSyncData.self_short_id || "")
                       + (String(page.peerSyncData.peer_short_id || "") !== "" ? (" · 队友：" + String(page.peerSyncData.peer_short_id)) : ""))
                color: Theme.faint
                font.family: Theme.family
                font.pixelSize: 11
                elide: Text.ElideRight
                textFormat: Text.PlainText
            }
        }

        SectionCard {
            title: "网络与本机授权"
            subtitle: viewModel ? viewModel.certificateSummary : ""
            contentPadding: 14

            Text {
                visible: viewModel ? (viewModel.certificateFingerprint !== "") : false
                text: "证书指纹：" + (viewModel ? viewModel.certificateFingerprint : "")
                color: Theme.faint
                font.family: Theme.family
                font.pixelSize: 11
                Layout.fillWidth: true
                elide: Text.ElideRight
            }
            RowLayout {
                spacing: 8
                ActionButton {
                    objectName: "removeCertificateButton"
                    text: "移除本机授权"
                    danger: true
                    implicitHeight: 30
                    font.pixelSize: 12
                    enabled: viewModel ? (!viewModel.running && !viewModel.busy) : false
                    onClicked: removeDialog.open()
                }
                ActionButton {
                    objectName: "repairNetworkButton"
                    text: "修复网络"
                    implicitHeight: 30
                    font.pixelSize: 12
                    onClicked: if (viewModel) viewModel.request_repair()
                }
            }
        }

        Item { Layout.fillHeight: true; implicitHeight: 6 }
    }
}
