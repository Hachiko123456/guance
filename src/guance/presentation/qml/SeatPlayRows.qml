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
    readonly property int columns: inlineCards ? inlineColumns : (compact && width >= 480 ? 2 : 1)
    implicitWidth: 0
    implicitHeight: rowsGrid.implicitHeight

    GridLayout {
        id: rowsGrid
        objectName: "seatPlayLayout"
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        columns: rowsRoot.columns
        columnSpacing: 8
        rowSpacing: rowsRoot.seatTiles ? 8 : (rowsRoot.inlineCards ? 3 : (compact ? 6 : 8))
        uniformCellHeights: rowsRoot.seatTiles
        uniformCellWidths: true

        Repeater {
            model: rowsRoot.rows
            Rectangle {
                id: seatTile
                required property var modelData
                objectName: "seatPlayRow-" + modelData.seat
                Layout.fillWidth: true
                Layout.preferredWidth: 1
                Layout.fillHeight: rowsRoot.seatTiles
                Layout.alignment: Qt.AlignTop
                implicitHeight: seatRowContent.implicitHeight + rowsRoot.rowPadding * 2
                radius: Theme.radiusMd
                color: modelData.active ? Theme.accentSoft : Theme.inset
                border.width: 1
                border.color: modelData.active ? Theme.accent : Theme.lineSubtle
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
                    columns: rowsRoot.inlineCards && !rowsRoot.seatTiles ? 2 : 1
                    rowSpacing: compact ? 4 : 6
                    columnSpacing: 4

                    RowLayout {
                        Layout.fillWidth: seatRowContent.columns === 1
                        Layout.preferredWidth: seatRowContent.columns === 2 ? 98 : -1
                        spacing: rowsRoot.inlineCards ? 3 : 6

                        Rectangle {
                            objectName: "finishRankBadge-" + modelData.seat
                            visible: (typeof modelData.finishRankLabel === "string")
                                     && modelData.finishRankLabel.length > 0
                                     && (modelData.finishRank === 1
                                         || modelData.finishRank === 2
                                         || modelData.finishRank === 3
                                         || modelData.finishRank === 4)
                            implicitWidth: rowsRoot.inlineCards ? 26 : compact ? 34 : 42
                            implicitHeight: compact ? 19 : 22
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
                            font.pixelSize: rowsRoot.seatTiles ? 12 : compact ? 10 : 12
                            font.bold: true
                        }

                        Text {
                            objectName: "seatLabel-" + modelData.seat
                            text: modelData.name
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: rowsRoot.seatTiles ? 13 : compact ? 10 : 12
                            font.weight: Font.DemiBold
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                        }

                        // Low-card alert badge (报单 / 报双)
                        Rectangle {
                            visible: rowsRoot.seatTiles && modelData.count > 0 && modelData.count <= 2 && modelData.finishRank <= 0
                            implicitHeight: 18
                            implicitWidth: alertTxt.implicitWidth + 10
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
                                font.pixelSize: 10
                                font.bold: true
                            }
                        }

                        Text {
                            text: modelData.count + " 张" + (modelData.active && !rowsRoot.inlineCards ? " · 行动中" : "")
                            color: modelData.active ? Theme.accent : (modelData.count <= 3 && modelData.count > 0 ? Theme.danger : Theme.muted)
                            font.family: Theme.family
                            font.pixelSize: rowsRoot.seatTiles ? 12 : compact ? 10 : 11
                            font.weight: modelData.active ? Font.DemiBold : Font.Normal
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
                                displayWidth: rowsRoot.seatTiles ? 26 : rowsRoot.inlineCards ? 16 : 0
                                displayHeight: rowsRoot.seatTiles ? 35 : rowsRoot.inlineCards ? 21 : 0
                            }
                        }
                        Rectangle {
                            visible: modelData.cards.length === 0
                            implicitHeight: rowsRoot.seatTiles ? 24 : rowsRoot.inlineCards ? 20 : 24
                            implicitWidth: emptyStateTxt.implicitWidth + 14
                            radius: Theme.radiusSm
                            color: modelData.kind === "pass" ? Theme.amberSoft : "transparent"
                            Text {
                                id: emptyStateTxt
                                anchors.centerIn: parent
                                text: modelData.kind === "pass" ? "过牌" : "未出牌"
                                color: modelData.kind === "pass" ? Theme.amber : Theme.faint
                                font.family: Theme.family
                                font.pixelSize: rowsRoot.seatTiles ? 11 : rowsRoot.compact ? 10 : 11
                                font.weight: modelData.kind === "pass" ? Font.Medium : Font.Normal
                            }
                        }
                    }
                }
            }
        }
    }
}
