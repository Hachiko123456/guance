import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic

Rectangle {
    id: counterRoot
    property var entries: []
    property int unseenTotal: 0
    property bool compact: false
    property bool split: false
    property string roundSummary: ""
    property bool activeTurn: false
    readonly property var guandanBaseRanks: [1, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2]
    readonly property var fallbackLabels: ({
        1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
        8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K", 14: "小王", 15: "大王"
    })
    readonly property var displayEntries: {
        if (!split && (!entries || entries.length === 0))
            return []
        const byRank = {}
        const src = entries || []
        let levelRank = 0
        for (let i = 0; i < src.length; ++i) {
            const item = src[i]
            if (item && item.rank !== undefined) {
                const r = Number(item.rank)
                byRank[r] = item
                if (levelRank === 0 && !!item.isLevel && r >= 1 && r <= 13)
                    levelRank = r
            }
        }
        const orderedRanks = [15, 14]
        if (levelRank >= 1 && levelRank <= 13)
            orderedRanks.push(levelRank)
        for (let i = 0; i < guandanBaseRanks.length; ++i) {
            const r = guandanBaseRanks[i]
            if (r !== levelRank)
                orderedRanks.push(r)
        }
        const hasLive = src.length > 0
        return orderedRanks.map(function(r) {
            if (hasLive && byRank[r])
                return byRank[r]
            return {
                rank: r,
                label: fallbackLabels[r] || String(r),
                remaining: -1,
                played: 0,
                inHand: 0,
                total: r >= 14 ? 2 : 8,
                isLevel: false,
                bombRisk: false
            }
        })
    }
    readonly property int panelPadding: split ? (compact ? 4 : 8) : 6
    implicitHeight: counterColumn.implicitHeight + panelPadding * 2
    radius: split ? Theme.radiusLg : 0
    color: Theme.panel
    border.width: split ? 1 : 0
    border.color: activeTurn && split ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.45) : Theme.line

    ColumnLayout {
        id: counterColumn
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.topMargin: counterRoot.panelPadding
        anchors.leftMargin: counterRoot.split ? counterRoot.panelPadding : 0
        anchors.rightMargin: counterRoot.split ? counterRoot.panelPadding : 0
        spacing: counterRoot.split && !counterRoot.compact ? 6 : 2

        RowLayout {
            Layout.fillWidth: true
            spacing: 7
            Text {
                text: "记牌器"
                color: Theme.ink
                font.family: Theme.family
                font.pixelSize: counterRoot.split && !counterRoot.compact ? 13 : 11
                font.weight: Font.DemiBold
            }
            Rectangle {
                visible: counterRoot.split && counterRoot.roundSummary !== ""
                Layout.fillWidth: true
                implicitHeight: counterRoot.compact ? 16 : 20
                radius: Theme.radiusPill
                color: counterRoot.activeTurn ? Theme.accentSoft : Theme.inset
                border.width: counterRoot.activeTurn ? 1 : 0
                border.color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.40)
                Text {
                    objectName: "mainGameMetrics"
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    text: counterRoot.roundSummary
                    color: counterRoot.activeTurn ? Theme.accent : Theme.muted
                    font.family: Theme.family
                    font.pixelSize: counterRoot.compact ? 10 : 11
                    font.weight: counterRoot.activeTurn ? Font.DemiBold : Font.Normal
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                }
            }
            Item { visible: !counterRoot.split || counterRoot.roundSummary === ""; Layout.fillWidth: true }
            RowLayout {
                spacing: 4
                Text { text: "外剩"; color: Theme.faint; font.family: Theme.family; font.pixelSize: counterRoot.compact ? 10 : 11 }
                Text {
                    objectName: "cardCounterTotal"
                    text: counterRoot.entries.length === 0 && counterRoot.split ? "—" : String(counterRoot.unseenTotal)
                    color: Theme.accent
                    font.family: Theme.family
                    font.pixelSize: counterRoot.split ? (counterRoot.compact ? 12 : 15) : 18
                    font.bold: true
                }
            }
        }

        Item {
            id: strip
            objectName: "cardCounterGrid"
            Layout.fillWidth: true
            readonly property int itemCount: counterRoot.displayEntries.length
            readonly property int tileGap: counterRoot.split ? (counterRoot.compact ? 2 : 3) : 2
            readonly property int minTileWidth: counterRoot.split ? (counterRoot.compact ? 26 : 27) : 27
            readonly property int capacity: Math.max(1, Math.floor((width + tileGap) / (minTileWidth + tileGap)))
            readonly property int rowCount: Math.ceil(itemCount / capacity)
            readonly property int columns: Math.ceil(itemCount / Math.max(1, rowCount))
            readonly property int tileWidth: Math.floor((width + tileGap) / Math.max(1, columns) - tileGap)
            readonly property int tileHeight: counterRoot.split ? (counterRoot.compact ? 26 : 46) : 46
            implicitHeight: Math.max(0, rowCount * (tileHeight + tileGap) - tileGap)

            Repeater {
                // Integer model keeps the 15 rank tiles alive across updates so
                // turn/table refreshes update values in place instead of flashing.
                model: counterRoot.displayEntries.length
                Rectangle {
                    id: counterCell
                    required property int index
                    readonly property var cellData: index < counterRoot.displayEntries.length
                        ? counterRoot.displayEntries[index]
                        : ({rank: index + 1, label: "", remaining: -1, played: 0, inHand: 0, total: 8, isLevel: false, bombRisk: false})
                    objectName: "cardCounterCell-" + cellData.rank
                    readonly property int rowNumber: Math.floor(index / Math.max(1, strip.columns))
                    readonly property int tilesInRow: Math.min(strip.columns, strip.itemCount - rowNumber * strip.columns)
                    readonly property int rowWidth: tilesInRow * (strip.tileWidth + strip.tileGap) - strip.tileGap
                    x: Math.floor((strip.width - rowWidth) / 2) + (index % strip.columns) * (strip.tileWidth + strip.tileGap)
                    y: rowNumber * (strip.tileHeight + strip.tileGap)
                    width: Math.max(0, strip.tileWidth)
                    height: strip.tileHeight
                    clip: true
                    property int remainingValue: Number(cellData.remaining !== undefined ? cellData.remaining : cellData.unseen)
                    readonly property bool jokerGroup: Number(cellData.rank) >= 14
                    readonly property bool redJoker: Number(cellData.rank) === 15
                    readonly property bool bombRisk: !!cellData.bombRisk || (!jokerGroup && remainingValue >= 4)
                    readonly property int quantityTier: remainingValue <= 0 ? 0 : remainingValue <= 2 ? 1 : remainingValue <= 4 ? 2 : 3
                    readonly property int totalCount: Math.max(1, Number(cellData.total || (jokerGroup ? 2 : 8)))
                    readonly property int playedCount: Math.max(0, Number(cellData.played || 0))
                    readonly property int inHandCount: Math.max(0, Number(cellData.inHand || 0))
                    readonly property bool showMicroBar: counterRoot.split && !counterRoot.compact && remainingValue >= 0

                    // Played-out ranks auto-dim so remaining live ranks pop forward immediately
                    opacity: remainingValue === 0 ? 0.30 : 1.0

                    color: quantityTier === 0 ? Theme.inset
                         : bombRisk ? Theme.amberSoft
                         : quantityTier === 1 ? Theme.dangerSoft
                         : quantityTier === 3 ? Theme.accentSoft
                         : Theme.inset
                    radius: counterRoot.compact ? 4 : Theme.radiusSm
                    border.width: cellData.isLevel ? 1.5 : 1
                    border.color: cellData.isLevel ? Theme.amber
                        : (bombRisk ? Qt.rgba(Theme.amber.r, Theme.amber.g, Theme.amber.b, 0.65)
                           : quantityTier === 0 ? Theme.lineSubtle
                           : quantityTier === 1 ? Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.28)
                           : quantityTier === 3 ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.30)
                           : Theme.lineSubtle)

                    // Top Zone: Prominent Poker-Rank Header Cap
                    Rectangle {
                        id: rankHeader
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        height: counterRoot.compact ? 11 : 19
                        color: cellData.isLevel ? Theme.amber
                             : counterCell.redJoker ? (Theme.dark ? "#3A1E24" : "#FEEBEB")
                             : counterCell.jokerGroup ? (Theme.dark ? "#1E2F3F" : "#EAF3FB")
                             : (Theme.dark ? "#223241" : "#FFFFFF")

                        Rectangle {
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.bottom: parent.bottom
                            height: 1
                            color: cellData.isLevel ? Qt.rgba(0, 0, 0, 0.22) : Theme.lineSubtle
                        }

                        Text {
                            objectName: "cardCounterRank-" + cellData.rank
                            anchors.fill: parent
                            text: cellData.label
                            color: cellData.isLevel ? "#181206"
                                 : counterCell.redJoker ? (Theme.dark ? "#FF7676" : "#C92A2A")
                                 : counterCell.jokerGroup ? (Theme.dark ? "#9AD4FF" : "#1F5480")
                                 : Theme.ink
                            font.family: counterCell.jokerGroup ? Theme.family : "Segoe UI"
                            font.pixelSize: counterCell.jokerGroup
                                ? (counterRoot.compact ? 8 : 10)
                                : (String(cellData.label).length >= 2
                                   ? (counterRoot.compact ? 9 : 12)
                                   : (counterRoot.compact ? 10 : 14))
                            font.bold: true
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }

                    // Bomb-risk corner dot when >=4 copies remain unseen outside hand
                    Rectangle {
                        visible: counterCell.bombRisk && counterCell.remainingValue >= 4 && !counterRoot.compact
                        anchors.top: rankHeader.bottom
                        anchors.right: parent.right
                        anchors.topMargin: 2
                        anchors.rightMargin: 2
                        width: 4
                        height: 4
                        radius: 2
                        color: Theme.amber
                    }

                    // Bottom Zone: Remaining Count
                    Text {
                        objectName: "cardCounterValue-" + cellData.rank
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: rankHeader.bottom
                        anchors.bottom: parent.bottom
                        anchors.bottomMargin: counterCell.showMicroBar ? 3 : 0
                        text: counterCell.remainingValue < 0 ? "—" : String(counterCell.remainingValue)
                        color: !counterRoot.split
                            ? (counterCell.remainingValue === 0 ? Theme.faint : counterCell.remainingValue <= 2 ? Theme.danger : Theme.ink)
                            : counterCell.quantityTier === 0 ? Theme.faint
                            : counterCell.quantityTier === 1 ? Theme.danger
                            : counterCell.quantityTier === 2 ? Theme.amber
                            : Theme.accent
                        font.family: "Segoe UI"
                        font.pixelSize: counterRoot.compact ? 11 : 17
                        font.bold: true
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }

                    // Bottom micro-bar showing own-hand (emerald) + played (muted) proportions
                    Rectangle {
                        visible: counterCell.showMicroBar
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.leftMargin: 3
                        anchors.rightMargin: 3
                        anchors.bottomMargin: 2
                        height: 2
                        radius: 1
                        color: Theme.lineSubtle
                        clip: true

                        Row {
                            anchors.fill: parent
                            Rectangle {
                                width: Math.round(parent.width * (counterCell.inHandCount / counterCell.totalCount))
                                height: parent.height
                                color: Theme.accent
                            }
                            Rectangle {
                                width: Math.round(parent.width * (counterCell.playedCount / counterCell.totalCount))
                                height: parent.height
                                color: Theme.faint
                                opacity: 0.55
                            }
                        }
                    }

                    Text {
                        objectName: "cardCounterLevel-" + cellData.rank
                        visible: false
                        text: "级"
                    }

                    Accessible.role: Accessible.StaticText
                    Accessible.name: cellData.label + "，" + (remainingValue < 0 ? "等待同步" : "外面剩余 " + remainingValue) + (cellData.isLevel ? "，级牌" : "")
                    ToolTip.visible: counterMouse.containsMouse && remainingValue >= 0
                    ToolTip.text: cellData.label + "：外剩 " + remainingValue + "（手牌 " + (cellData.inHand || 0) + " · 已出 " + (cellData.played || 0) + "）"
                        + (counterCell.bombRisk ? " · 潜在炸弹风险" : "")
                    ToolTip.delay: 350
                    MouseArea { id: counterMouse; anchors.fill: parent; hoverEnabled: true; acceptedButtons: Qt.NoButton }
                }
            }
        }
    }
}
