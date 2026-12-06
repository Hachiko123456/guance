import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic

Item {
    id: statsPage
    objectName: "statsPage"

    readonly property var winStatsData: viewModel.winStats || ({})
    readonly property var winStatsSession: winStatsData.session || ({})
    readonly property var winStatsCurrentModel: winStatsData.current_model || ({})
    readonly property var winStatsTotal: winStatsData.total || ({})
    readonly property var trendPoints: winStatsData.trend || []
    readonly property var recentMatches: winStatsData.recent_matches || []
    readonly property var modeComparison: winStatsData.mode_comparison || ({})
    readonly property var doubleStatsData: (winStatsData && winStatsData.double_stats) ? winStatsData.double_stats : ({})
    readonly property var comboDistribution: winStatsData.combo_distribution || []
    readonly property var telemetryData: winStatsData.telemetry || ({})
    readonly property var topPauses: telemetryData.top_pauses || []
    readonly property bool narrow: width < 440
    readonly property int pad: narrow ? 10 : 14
    readonly property int desiredContentHeight: Math.ceil(statsColumn.implicitHeight + 18)

    function levelName(lvl) {
        if (lvl === 1 || lvl === 14) return "A"
        if (lvl === 13) return "K"
        if (lvl === 12) return "Q"
        if (lvl === 11) return "J"
        return String(lvl)
    }

    Flickable {
        anchors.fill: parent
        contentWidth: width
        contentHeight: statsColumn.implicitHeight + 10
        interactive: contentHeight > height
        flickableDirection: Flickable.VerticalFlick
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        ScrollBar.vertical: ScrollBar {}

        ColumnLayout {
            id: statsColumn
            width: parent.width
            spacing: 10

            // MAIN KPI & TREND CARD
            Rectangle {
                id: winStatsCard
                objectName: "winStatsCard"
                Layout.fillWidth: true
                implicitHeight: cardCol.implicitHeight + statsPage.pad * 2
                radius: Theme.radiusLg
                color: Theme.panel
                border.color: Theme.line

                ColumnLayout {
                    id: cardCol
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: statsPage.pad
                    spacing: 10

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text {
                            text: "战绩与数据分析"
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: 16
                            font.weight: Font.DemiBold
                        }
                        Text {
                            objectName: "winStatsLastResultText"
                            visible: !!statsPage.winStatsData.last_result
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: statsPage.winStatsData.last_result || ""
                            color: Theme.accent
                            font.family: Theme.family
                            font.pixelSize: 12
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                        }
                        Item { visible: !statsPage.winStatsData.last_result; Layout.fillWidth: true }
                    }

                    Flow {
                        Layout.fillWidth: true
                        spacing: 6
                        ActionButton {
                            objectName: "winStatsExportButton"
                            text: "导出 CSV"
                            subtle: true
                            enabled: Number(statsPage.winStatsTotal.games || 0) > 0
                            font.pixelSize: 12
                            implicitHeight: 28
                            horizontalPadding: 10
                            onClicked: viewModel.request_export_win_stats()
                        }
                        ActionButton {
                            objectName: "winStatsResetSessionButton"
                            text: "清零本轮"
                            subtle: true
                            enabled: Number(statsPage.winStatsSession.games || 0) > 0
                            font.pixelSize: 12
                            implicitHeight: 28
                            horizontalPadding: 10
                            onClicked: viewModel.request_reset_session_win_stats()
                        }
                        ActionButton {
                            objectName: "winStatsClearAllButton"
                            text: "清空历史"
                            subtle: true
                            enabled: Number(statsPage.winStatsTotal.games || 0) > 0
                            font.pixelSize: 12
                            implicitHeight: 28
                            horizontalPadding: 10
                            onClicked: viewModel.request_clear_all_win_stats()
                        }
                    }

                    Text {
                        objectName: "winStatsExportFeedbackText"
                        visible: (viewModel.winStatsExportFeedback || "") !== ""
                        Layout.fillWidth: true
                        text: viewModel.winStatsExportFeedback || ""
                        color: Theme.accent
                        font.family: Theme.family
                        font.pixelSize: 12
                        textFormat: Text.PlainText
                        elide: Text.ElideRight
                    }

                    // 3 KPI TILES
                    GridLayout {
                        Layout.fillWidth: true
                        columns: statsPage.narrow ? 1 : 3
                        columnSpacing: 8
                        rowSpacing: 8
                        uniformCellWidths: true

                        Repeater {
                            model: [
                                {
                                    title: "本轮对局",
                                    objName: "winStatsSessionTile",
                                    stats: statsPage.winStatsSession,
                                    extra: "连势 " + (statsPage.winStatsSession.streak_label || "—")
                                },
                                {
                                    title: "当前模型",
                                    objName: "winStatsCurrentModelTile",
                                    stats: statsPage.winStatsCurrentModel,
                                    extra: statsPage.winStatsData.current_model_id || "未选模型"
                                },
                                {
                                    title: "历史累计",
                                    objName: "winStatsTotalTile",
                                    stats: statsPage.winStatsTotal,
                                    extra: "自动 " + (statsPage.winStatsTotal.autoplay_games || 0) + " 局"
                                }
                            ]
                            Rectangle {
                                required property var modelData
                                objectName: modelData.objName
                                Layout.fillWidth: true
                                implicitHeight: tileCol.implicitHeight + 18
                                radius: Theme.radiusMd
                                color: Theme.inset
                                border.color: Theme.lineSubtle
                                ColumnLayout {
                                    id: tileCol
                                    anchors.fill: parent
                                    anchors.margins: 9
                                    spacing: 4
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text {
                                            text: modelData.title
                                            color: Theme.muted
                                            font.family: Theme.family
                                            font.pixelSize: 11
                                            font.weight: Font.Medium
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: (modelData.stats.wins || 0) + "胜 " + (modelData.stats.losses || 0) + "负"
                                            color: Theme.ink
                                            font.family: Theme.family
                                            font.pixelSize: 11
                                        }
                                    }
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text {
                                            objectName: modelData.objName + "Rate"
                                            text: modelData.stats.win_rate_text || "—"
                                            color: Number(modelData.stats.games || 0) === 0 ? Theme.faint
                                                 : Number(modelData.stats.win_rate || 0) >= 50 ? Theme.accent : Theme.danger
                                            font.family: Theme.family
                                            font.pixelSize: 22
                                            font.bold: true
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: (modelData.stats.grade_sum_text || "0") + "级 (" + (modelData.stats.mean_grade_text || "0.00") + ")"
                                            color: Theme.muted
                                            font.family: Theme.family
                                            font.pixelSize: 11
                                        }
                                    }
                                    Text {
                                        Layout.fillWidth: true
                                        text: modelData.extra
                                        color: Theme.faint
                                        font.family: Theme.family
                                        font.pixelSize: 11
                                        textFormat: Text.PlainText
                                        elide: Text.ElideRight
                                    }
                                }
                            }
                        }
                    }

                    // CUMULATIVE NET-GRADE TREND SPARKLINE
                    SparklineChart {
                        objectName: "winStatsTrendChart"
                        visible: Number(statsPage.winStatsTotal.games || 0) > 0
                        Layout.fillWidth: true
                        points: statsPage.trendPoints
                    }

                    Text {
                        visible: Number(statsPage.winStatsTotal.games || 0) === 0
                        Layout.fillWidth: true
                        text: "暂无已结算对局记录；完成实盘对局后会自动记录胜率、级分走势、局时长与推理遥测。"
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }

                    // 6-TIER STACKED BAR + BREAKDOWN TEXT
                    ColumnLayout {
                        visible: Number(statsPage.winStatsTotal.games || 0) > 0
                        Layout.fillWidth: true
                        spacing: 6

                        Rectangle {
                            Layout.fillWidth: true
                            implicitHeight: 10
                            radius: 5
                            color: Theme.inset
                            clip: true
                            readonly property int totalGames: Math.max(1, Number(statsPage.winStatsTotal.games || 1))
                            Row {
                                anchors.fill: parent
                                Rectangle { width: Math.round(parent.width * Number(statsPage.winStatsTotal.double_wins || 0) / parent.parent.totalGames); height: parent.height; color: Theme.accent }
                                Rectangle { width: Math.round(parent.width * Number(statsPage.winStatsTotal.single_wins || 0) / parent.parent.totalGames); height: parent.height; color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.65) }
                                Rectangle { width: Math.round(parent.width * Number(statsPage.winStatsTotal.narrow_wins || 0) / parent.parent.totalGames); height: parent.height; color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.35) }
                                Rectangle { width: Math.round(parent.width * Number(statsPage.winStatsTotal.narrow_losses || 0) / parent.parent.totalGames); height: parent.height; color: Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.35) }
                                Rectangle { width: Math.round(parent.width * Number(statsPage.winStatsTotal.single_losses || 0) / parent.parent.totalGames); height: parent.height; color: Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.65) }
                                Rectangle { width: Math.round(parent.width * Number(statsPage.winStatsTotal.double_losses || 0) / parent.parent.totalGames); height: parent.height; color: Theme.danger }
                            }
                        }

                        Text {
                            objectName: "winStatsTierBreakdown"
                            Layout.fillWidth: true
                            text: "分布：双上(+3) " + (statsPage.winStatsTotal.double_wins || 0)
                                + " · 单上(+2) " + (statsPage.winStatsTotal.single_wins || 0)
                                + " · 小胜(+1) " + (statsPage.winStatsTotal.narrow_wins || 0)
                                + "  |  小负(-1) " + (statsPage.winStatsTotal.narrow_losses || 0)
                                + " · 单下(-2) " + (statsPage.winStatsTotal.single_losses || 0)
                                + " · 双下(-3) " + (statsPage.winStatsTotal.double_losses || 0)
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: 11
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                        }
                    }

                    // RECENT RESULT STRIP
                    Flow {
                        objectName: "winStatsRecentFlow"
                        visible: (statsPage.winStatsData.recent || []).length > 0
                        Layout.fillWidth: true
                        spacing: 5
                        Text {
                            text: "近期："
                            color: Theme.faint
                            font.family: Theme.family
                            font.pixelSize: 11
                            font.bold: true
                        }
                        Repeater {
                            model: statsPage.winStatsData.recent || []
                            Rectangle {
                                required property var modelData
                                radius: Theme.radiusSm
                                color: modelData.won ? Theme.accentSoft : Theme.dangerSoft
                                border.width: 1
                                border.color: modelData.won
                                    ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.35)
                                    : Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.35)
                                implicitWidth: recentLabel.implicitWidth + 12
                                implicitHeight: recentLabel.implicitHeight + 5
                                Text {
                                    id: recentLabel
                                    anchors.centerIn: parent
                                    text: modelData.short_label + (modelData.grade_delta > 0 ? " +" : " ") + modelData.grade_delta
                                    color: modelData.won ? Theme.accent : Theme.danger
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                    textFormat: Text.PlainText
                                }
                            }
                        }
                    }

                    // AUTOPLAY vs ASSISTED COMPARISON
                    GridLayout {
                        visible: Number((statsPage.modeComparison.autoplay || ({})).games || 0) > 0
                              && Number((statsPage.modeComparison.assisted || ({})).games || 0) > 0
                        Layout.fillWidth: true
                        columns: 2
                        columnSpacing: 8
                        uniformCellWidths: true

                        Repeater {
                            model: [
                                {label: "自动出牌模式", data: statsPage.modeComparison.autoplay || ({}), tone: "accent"},
                                {label: "手动辅助模式", data: statsPage.modeComparison.assisted || ({}), tone: "info"}
                            ]
                            Rectangle {
                                required property var modelData
                                Layout.fillWidth: true
                                implicitHeight: modeCol.implicitHeight + 14
                                radius: Theme.radiusMd
                                color: Theme.inset
                                border.color: Theme.lineSubtle
                                ColumnLayout {
                                    id: modeCol
                                    anchors.fill: parent
                                    anchors.margins: 7
                                    spacing: 2
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: modelData.label; color: Theme.muted; font.family: Theme.family; font.pixelSize: 11; Layout.fillWidth: true }
                                        Text { text: (modelData.data.games || 0) + " 局"; color: Theme.faint; font.family: Theme.family; font.pixelSize: 11 }
                                    }
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text {
                                            text: modelData.data.win_rate_text || "—"
                                            color: modelData.tone === "accent" ? Theme.accent : Theme.info
                                            font.family: Theme.family
                                            font.pixelSize: 16
                                            font.bold: true
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: "均 " + (modelData.data.mean_grade_text || "0.00") + " 级"
                                            color: Theme.muted
                                            font.family: Theme.family
                                            font.pixelSize: 11
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // PER-LEVEL HEATMAP CHIPS
                    Flow {
                        objectName: "winStatsByLevelFlow"
                        visible: (statsPage.winStatsData.by_level || []).length > 0
                        Layout.fillWidth: true
                        spacing: 5
                        Text {
                            text: "按级牌："
                            color: Theme.faint
                            font.family: Theme.family
                            font.pixelSize: 11
                            font.bold: true
                        }
                        Repeater {
                            model: statsPage.winStatsData.by_level || []
                            Rectangle {
                                required property var modelData
                                readonly property real wr: Number(modelData.win_rate || 0)
                                radius: Theme.radiusSm
                                color: wr >= 55 ? Theme.accentSoft : (wr < 45 ? Theme.dangerSoft : Theme.inset)
                                border.color: wr >= 55 ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.35)
                                            : (wr < 45 ? Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.35) : Theme.lineSubtle)
                                implicitWidth: levelChipText.implicitWidth + 12
                                implicitHeight: levelChipText.implicitHeight + 5
                                Text {
                                    id: levelChipText
                                    anchors.centerIn: parent
                                    text: "打" + statsPage.levelName(modelData.level) + " " + (modelData.win_rate_text || "—")
                                        + " (" + (modelData.wins || 0) + "/" + (modelData.games || 0) + ")"
                                    color: wr >= 55 ? Theme.accent : (wr < 45 ? Theme.danger : Theme.ink)
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                    textFormat: Text.PlainText
                                }
                            }
                        }
                    }

                    // PER-MODEL VISUAL LEADERBOARD
                    ColumnLayout {
                        objectName: "winStatsByModelList"
                        visible: (statsPage.winStatsData.by_model || []).length > 0
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: "分模型横评"
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: 12
                            font.weight: Font.DemiBold
                        }
                        Repeater {
                            model: statsPage.winStatsData.by_model || []
                            DistributionBar {
                                required property var modelData
                                label: (modelData.is_current ? "● " : "") + modelData.model_id
                                highlightLabel: !!modelData.is_current
                                valueText: modelData.wins + "胜" + modelData.losses + "负 · " + modelData.win_rate_text
                                    + " · " + modelData.grade_sum_text + "级 (" + modelData.mean_grade_text + ")"
                                ratio: Number(modelData.win_rate || 0) / 100.0
                                fillColor: Number(modelData.win_rate || 0) >= 50 ? Theme.accent : Theme.danger
                            }
                        }
                    }

                    // TELEMETRY + TOP PAUSES + COMBO DISTRIBUTION
                    Text {
                        objectName: "winStatsTelemetryText"
                        visible: !!(statsPage.telemetryData.summary_text)
                        Layout.fillWidth: true
                        text: "推理性能：" + (statsPage.telemetryData.summary_text || "")
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: 11
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                    }

                    Text {
                        objectName: "winStatsDoubleSummaryText"
                        visible: !!(statsPage.doubleStatsData && statsPage.doubleStatsData.summary_text)
                        Layout.fillWidth: true
                        text: "开局加倍统计：" + (statsPage.doubleStatsData.summary_text || "")
                        color: Theme.amber
                        font.family: Theme.family
                        font.pixelSize: 11
                        font.weight: Font.Medium
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                    }

                    Flow {
                        visible: statsPage.topPauses.length > 0
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: "高频暂停："
                            color: Theme.amber
                            font.family: Theme.family
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                        }
                        Repeater {
                            model: statsPage.topPauses
                            Rectangle {
                                required property var modelData
                                radius: Theme.radiusSm
                                color: Theme.amberSoft
                                border.color: Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.35)
                                implicitWidth: pauseTxt.implicitWidth + 10
                                implicitHeight: pauseTxt.implicitHeight + 4
                                Text {
                                    id: pauseTxt
                                    anchors.centerIn: parent
                                    text: modelData.reason + " ×" + modelData.count
                                    color: Theme.amber
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                }
                            }
                        }
                    }

                    Flow {
                        visible: statsPage.comboDistribution.length > 0
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: "主力牌型："
                            color: Theme.faint
                            font.family: Theme.family
                            font.pixelSize: 11
                            font.bold: true
                        }
                        Repeater {
                            model: statsPage.comboDistribution
                            Rectangle {
                                required property var modelData
                                radius: Theme.radiusSm
                                color: Theme.inset
                                border.color: Theme.lineSubtle
                                implicitWidth: comboTxt.implicitWidth + 10
                                implicitHeight: comboTxt.implicitHeight + 4
                                Text {
                                    id: comboTxt
                                    anchors.centerIn: parent
                                    text: modelData.label + " " + modelData.share_text
                                    color: Theme.muted
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                }
                            }
                        }
                    }
                }
            }

            // RECENT MATCHES DETAIL TABLE (collapsible, open when <= 8 games else compact)
            SectionCard {
                visible: statsPage.recentMatches.length > 0
                title: "近期对局明细"
                subtitle: "显示最近 " + statsPage.recentMatches.length + " 局的时长、名次、模型与模式"
                collapsible: true
                expanded: true
                contentPadding: statsPage.pad

                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    Repeater {
                        model: statsPage.recentMatches.slice(0, 12)
                        Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: matchRow.implicitHeight + 10
                            radius: Theme.radiusSm
                            color: Theme.inset
                            border.color: Theme.lineSubtle
                            RowLayout {
                                id: matchRow
                                anchors.fill: parent
                                anchors.leftMargin: 8
                                anchors.rightMargin: 8
                                anchors.topMargin: 5
                                anchors.bottomMargin: 5
                                spacing: 8

                                Rectangle {
                                    implicitWidth: 44
                                    implicitHeight: 20
                                    radius: Theme.radiusSm
                                    color: modelData.won ? Theme.accentSoft : Theme.dangerSoft
                                    Text {
                                        anchors.centerIn: parent
                                        text: modelData.short_label + (modelData.grade_delta > 0 ? "+" : "") + modelData.grade_delta
                                        color: modelData.won ? Theme.accent : Theme.danger
                                        font.family: Theme.family
                                        font.pixelSize: 10
                                        font.bold: true
                                    }
                                }
                                Text {
                                    text: "打" + statsPage.levelName(modelData.level)
                                    color: Theme.ink
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                    font.weight: Font.Medium
                                    Layout.preferredWidth: 28
                                }
                                Text {
                                    text: "名次 " + (modelData.rank_text || "—")
                                    color: Theme.muted
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                    Layout.preferredWidth: 56
                                }
                                Text {
                                    Layout.fillWidth: true
                                    text: modelData.model_id
                                    color: Theme.muted
                                    font.family: Theme.family
                                    font.pixelSize: 11
                                    elide: Text.ElideRight
                                }
                                Rectangle {
                                    visible: !!modelData.doubled || modelData.double_decision === "dry_run_would_double"
                                    implicitHeight: 17
                                    implicitWidth: dblTagText.implicitWidth + 10
                                    radius: Theme.radiusPill
                                    color: modelData.doubled ? Theme.amberSoft : Theme.inset
                                    border.color: modelData.doubled
                                        ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.45)
                                        : Theme.lineSubtle
                                    Text {
                                        id: dblTagText
                                        anchors.centerIn: parent
                                        text: modelData.doubled ? "2×" : "干跑2×"
                                        color: modelData.doubled ? Theme.amber : Theme.muted
                                        font.family: Theme.family
                                        font.pixelSize: 9
                                        font.bold: true
                                    }
                                    HoverHandler { id: dblTagHover }
                                    ToolTip.visible: dblTagHover.hovered
                                    ToolTip.text: {
                                        const s = (modelData.opening_strength !== undefined && modelData.opening_strength !== null)
                                            ? ("牌力 " + Number(modelData.opening_strength).toFixed(2) + " 分")
                                            : ""
                                        const tag = modelData.doubled ? "开局实战 2× 加倍" : "开局干跑演练应加倍"
                                        return s ? (tag + " · " + s) : tag
                                    }
                                }
                                Rectangle {
                                    visible: !!modelData.autoplay_used
                                    implicitHeight: 17
                                    implicitWidth: 32
                                    radius: Theme.radiusPill
                                    color: Theme.accentSoft
                                    Text { anchors.centerIn: parent; text: "自动"; color: Theme.accent; font.family: Theme.family; font.pixelSize: 9; font.bold: true }
                                }
                                Text {
                                    visible: (modelData.duration_text || "—") !== "—"
                                    text: modelData.duration_text
                                    color: Theme.faint
                                    font.family: Theme.family
                                    font.pixelSize: 10
                                }
                                Text {
                                    visible: !statsPage.narrow && !!(modelData.time_text)
                                    text: modelData.time_text || ""
                                    color: Theme.faint
                                    font.family: Theme.family
                                    font.pixelSize: 10
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
