import QtQuick
import QtQuick.Layouts

Rectangle {
    id: root
    property string title: ""
    property string subtitle: ""
    property bool collapsible: false
    property bool expanded: true
    property bool accentBorder: false
    property int contentPadding: 14
    default property alias contentData: bodyColumn.data
    property alias headerAccessory: accessorySlot.data

    Layout.fillWidth: true
    implicitHeight: mainColumn.implicitHeight + contentPadding * 2
    radius: Theme.radiusLg
    color: Theme.panel
    border.width: 1
    border.color: accentBorder ? Theme.accent : Theme.lineSubtle

    ColumnLayout {
        id: mainColumn
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: root.contentPadding
        spacing: root.expanded && root.title !== "" ? 10 : 0

        RowLayout {
            visible: root.title !== "" || accessorySlot.children.length > 0
            Layout.fillWidth: true
            spacing: 8

            Item {
                Layout.fillWidth: true
                implicitHeight: titleStack.implicitHeight
                ColumnLayout {
                    id: titleStack
                    anchors.left: parent.left
                    anchors.right: parent.right
                    spacing: 2
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            visible: root.collapsible
                            text: root.expanded ? "▾" : "▸"
                            color: Theme.muted
                            font.family: Theme.family
                            font.pixelSize: 12
                        }
                        Text {
                            text: root.title
                            color: Theme.ink
                            font.family: Theme.family
                            font.pixelSize: 15
                            font.weight: Font.DemiBold
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                    Text {
                        visible: root.subtitle !== ""
                        text: root.subtitle
                        color: Theme.muted
                        font.family: Theme.family
                        font.pixelSize: 11
                        textFormat: Text.PlainText
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                }
                MouseArea {
                    anchors.fill: parent
                    enabled: root.collapsible
                    cursorShape: root.collapsible ? Qt.PointingHandCursor : Qt.ArrowCursor
                    onClicked: root.expanded = !root.expanded
                }
            }

            RowLayout {
                id: accessorySlot
                spacing: 6
            }
        }

        ColumnLayout {
            id: bodyColumn
            visible: !root.collapsible || root.expanded
            Layout.fillWidth: true
            spacing: 8
        }
    }
}
