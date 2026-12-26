import QtQuick
import QtQuick.Layouts

Item {
    id: rowsRoot
    property var rows: []
    property bool compact: false
    property bool inlineCards: false
    property int inlineColumns: 1
    property bool seatTiles: false
    property int cardSpacing: compact ? 2 : 5
    property int rowPadding: compact ? 6 : 10
    readonly property bool spatialFourSeats: seatTiles && rows && rows.length === 4
    readonly property int columns: spatialFourSeats ? 2 : (inlineCards ? inlineColumns : (compact && width >= 480 ? 2 : 1))
    implicitWidth: 0
    implicitHeight: rowsGrid.implicitHeight

    // Map `rows` indices (0=自己, 1=右家, 2=对家, 3=左家) onto authentic WeChat table orientation
    // while strictly preserving Repeater instantiation order for `_walk_quick_items` test contracts.
    function targetRow(idx) {
        if (!spatialFourSeats)
            return Math.floor(idx / Math.max(1, rowsGrid.columns))
        if (!compact) {
            // Spacious cross layout: Top=对家(2), Mid=左家(3) | 右家(1), Bottom=自己(0)
            if (idx === 2) return 0
            if (idx === 3 || idx === 1) return 1
            return 2
        }
        // Compact 2x2 spatial layout: Row 0 = 对家(2) | 右家(1); Row 1 = 左家(3) | 自己(0)
        return (idx === 2 || idx === 1) ? 0 : 1
    }

    function targetCol(idx) {
        if (!spatialFourSeats)
            return idx % Math.max(1, rowsGrid.columns)
        if (!compact) {
            if (idx === 1) return 1
            return 0
        }
        return (idx === 1 || idx === 0) ? 1 : 0
    }

    function targetColSpan(idx) {
        if (spatialFourSeats && !compact && (idx === 2 || idx === 0))
            return 2
        return 1
    }

    GridLayout {
        id: rowsGrid
        objectName: "seatPlayLayout"
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        columns: rowsRoot.columns
        columnSpacing: rowsRoot.compact ? (rowsRoot.rowPadding <= 3 ? 4 : 6) : 8
        rowSpacing: rowsRoot.seatTiles ? (rowsRoot.rowPadding <= 3 ? 3 : (rowsRoot.compact ? 5 : 7)) : (rowsRoot.inlineCards ? 3 : (compact ? 6 : 8))
        uniformCellHeights: rowsRoot.spatialFourSeats ? rowsRoot.compact : rowsRoot.seatTiles
        uniformCellWidths: true

        Repeater {
            model: rowsRoot.rows
            Rectangle {
                id: seatTile
                required property int index
                required property var modelData
                objectName: "seatPlayRow-" + modelData.seat
                Layout.row: rowsRoot.targetRow(index)
                Layout.column: rowsRoot.targetCol(index)
                Layout.columnSpan: rowsRoot.targetColSpan(index)
                Layout.fillWidth: true
                Layout.preferredWidth: 1
                Layout.fillHeight: rowsRoot.seatTiles
                Layout.alignment: Qt.AlignTop
                readonly property bool compactInlineTile: (rowsRoot.inlineCards && !rowsRoot.seatTiles)
                    || (rowsRoot.spatialFourSeats && rowsRoot.compact && rowsRoot.inlineCards)
                implicitHeight: seatRowContent.implicitHeight + rowsRoot.rowPadding * 2
                radius: Theme.radiusMd
                color: modelData.active ? Theme.accentSoft : Theme.inset
                border.width: modelData.active ? 1 : 0
                border.color: Theme.accent
                clip: true

                // Crisp left accent rail for active turn
                Rectangle {
                    visible: !!seatTile.modelData.active
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: 3
                    color: Theme.accent
                }

                GridLayout {
                    id: seatRowContent
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: rowsRoot.rowPadding
                    anchors.leftMargin: rowsRoot.rowPadding + (seatTile.modelData.active ? 2 : 0)
                    columns: seatTile.compactInlineTile ? 2 : 1
                    rowSpacing: compact ? 3 : 5
                    columnSpacing: 4

                    RowLayout {
                        Layout.fillWidth: seatRowContent.columns === 1
                        Layout.preferredWidth: seatRowContent.columns === 2
                            ? (rowsRoot.spatialFourSeats
                               ? (rowsRoot.rowPadding <= 3
                                  ? -1
                                  : Math.min(96, Math.max(70, Math.floor(seatTile.width * 0.42))))
                               : 98)
                            : -1
                        Layout.maximumWidth: (seatRowContent.columns === 2 && rowsRoot.spatialFourSeats && rowsRoot.rowPadding <= 3)
                            ? Math.max(62, Math.floor(seatTile.width * 0.46))
                            : -1
                        spacing: seatTile.compactInlineTile ? 3 : 6

                        Rectangle {
                            objectName: "finishRankBadge-" + modelData.seat
                            visible: (typeof modelData.finishRankLabel === "string")
                                     && modelData.finishRankLabel.length > 0
                                     && (modelData.finishRank === 1
                                         || modelData.finishRank === 2
                                         || modelData.finishRank === 3
                                         || modelData.finishRank === 4)
                            implicitWidth: seatTile.compactInlineTile ? 26 : compact ? 34 : 42
                            implicitHeight: compact ? 18 : 22
                            radius: Theme.radiusSm
                            color: modelData.finishRank === 1 ? "#F4D27A"
                                 : (modelData.finishRank === 2 ? "#D6DEE8"
                                 : (modelData.finishRank === 3 ? "#D9A06D" : Theme.inset))
                            Text {
                                anchors.fill: parent
                                text: modelData.finishRankLabel
                                color: modelData.finishRank === 4 ? Theme.ink : "#17202A"
                                font.family: Theme.family
                                font.pixelSize: compact ? 9 : 11
                                font.bold: true
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                        }

                        Text {
                            text: modelData.arrow || ""
                            visible: typeof modelData.arrow === "string" && modelData.arrow !== ""
                            color: Theme.accent
                            font.family: Theme.family
                            font.pixelSize: (rowsRoot.seatTiles && !rowsRoot.compact) ? 12 : 10
                            font.bold: true
                        }

                        Text {
                            objectName: "seatLabel-" + modelData.seat
                            text: modelData.name
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: (rowsRoot.seatTiles && !rowsRoot.compact) ? 13 : (compact ? 11 : 12)
                            font.weight: Font.DemiBold
                            Layout.fillWidth: !rowsRoot.spatialFourSeats || rowsRoot.compact || seatTile.index !== 2
                            elide: Text.ElideRight
                        }

                        // Restrained teammate badge on top-row partner tile
                        Rectangle {
                            visible: rowsRoot.spatialFourSeats && !rowsRoot.compact && seatTile.index === 2
                            implicitHeight: 16
                            implicitWidth: allyTagTxt.implicitWidth + 8
                            radius: Theme.radiusPill
                            color: Theme.infoSoft
                            Text {
                                id: allyTagTxt
                                anchors.centerIn: parent
                                text: "盟友"
                                color: Theme.info
                                font.family: Theme.family
                                font.pixelSize: 9
                                font.weight: Font.DemiBold
                            }
                        }

                        Item {
                            visible: rowsRoot.spatialFourSeats && !rowsRoot.compact && seatTile.index === 2
                            Layout.fillWidth: true
                        }

                        // Low-card alert badge (报单 / 报双)
                        Rectangle {
                            visible: rowsRoot.seatTiles && modelData.count > 0 && modelData.count <= 2 && modelData.finishRank <= 0
                            implicitHeight: rowsRoot.compact ? 16 : 18
                            implicitWidth: alertTxt.implicitWidth + (rowsRoot.compact ? 8 : 10)
                            radius: Theme.radiusPill
                            color: Theme.dangerSoft
                            border.width: 1
                            border.color: Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, 0.5)
                            Text {
                                id: alertTxt
                                anchors.centerIn: parent
                                text: modelData.count === 1 ? "报单" : "报双"
                                color: Theme.danger
                                font.family: Theme.family
                                font.pixelSize: rowsRoot.compact ? 9 : 10
                                font.bold: true
                            }
                        }

                        Text {
                            text: modelData.count + " 张" + (modelData.active && !seatTile.compactInlineTile ? " · 行动中" : "")
                            color: modelData.active ? Theme.accent
                                 : (modelData.count > 0 && modelData.count <= 2 && modelData.finishRank <= 0) ? Theme.danger
                                 : (modelData.count >= 3 && modelData.count <= 5 && modelData.finishRank <= 0) ? Theme.amber
                                 : Theme.muted
                            font.family: Theme.family
                            font.pixelSize: (rowsRoot.seatTiles && !rowsRoot.compact) ? 12 : (compact ? 10 : 11)
                            font.weight: (modelData.active || (modelData.count > 0 && modelData.count <= 5 && modelData.finishRank <= 0))
                                ? Font.DemiBold : Font.Normal
                        }
                    }

                    Flow {
                        objectName: "seatPlayFlow-" + modelData.seat
                        Layout.fillWidth: true
                        spacing: rowsRoot.cardSpacing
                        clip: false
                        Repeater {
                            model: modelData.cards
                            CardFace {
                                required property var modelData
                                cardData: modelData
                                mini: rowsRoot.compact
                                publicPlay: rowsRoot.compact
                                displayWidth: (rowsRoot.seatTiles && !rowsRoot.compact) ? 26 : (seatTile.compactInlineTile ? (rowsRoot.rowPadding <= 3 ? 16 : 18) : 0)
                                displayHeight: (rowsRoot.seatTiles && !rowsRoot.compact) ? 35 : (seatTile.compactInlineTile ? (rowsRoot.rowPadding <= 3 ? 21 : 24) : 0)
                            }
                        }
                        Rectangle {
                            visible: modelData.cards.length === 0
                            implicitHeight: (rowsRoot.seatTiles && !rowsRoot.compact) ? 24 : (seatTile.compactInlineTile ? (rowsRoot.rowPadding <= 3 ? 18 : 20) : 24)
                            implicitWidth: emptyStateTxt.implicitWidth + (seatTile.compactInlineTile ? 10 : 14)
                            radius: Theme.radiusSm
                            color: modelData.kind === "pass" ? Theme.amberSoft : "transparent"
                            Text {
                                id: emptyStateTxt
                                anchors.centerIn: parent
                                text: modelData.kind === "pass" ? "过牌" : "未出牌"
                                color: modelData.kind === "pass" ? Theme.amber : Theme.faint
                                font.family: Theme.family
                                font.pixelSize: (rowsRoot.seatTiles && !rowsRoot.compact) ? 11 : (rowsRoot.compact ? 10 : 11)
                                font.weight: modelData.kind === "pass" ? Font.Medium : Font.Normal
                            }
                        }
                    }
                }
            }
        }
    }
}
